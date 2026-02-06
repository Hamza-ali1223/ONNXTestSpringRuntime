
# End-to-End Guide: Train in Python → Export to ONNX → Run Inference in Java (Spring Boot)

**Audience:** Backend developers (Java/Spring Boot) with little or no ML background  
**Goal:** You can take a model trained in Python, freeze it as an `.onnx` file, and serve predictions from a Java/Spring Boot API reliably.

---

## 0) What this guide covers (high level)

You will learn:

1. **What we’re building:** a simple “ML inference microservice” in Java that uses a model trained in Python.
2. **Core concepts:** training vs inference, preprocessing, feature contracts, ONNX, ONNX Runtime.
3. **Full working example:** Iris multi-class classifier (StandardScaler + Logistic Regression) trained in Python → exported to ONNX → run in Spring Boot.
4. **How to debug and avoid common mistakes:** output names, probability outputs, float32, batch dimension, native library issues.
5. **Best practices you can reuse** for future projects.

---

## 1) Concepts you must understand (no ML background needed)

### 1.1 What is a “model” (simple)
A machine learning model is basically a function:

> **inputs → prediction**

Example:
- input: `[sepalLength, sepalWidth, petalLength, petalWidth]`
- output: `"setosa"` (plus probabilities)

### 1.2 Training vs inference (the most important distinction)

#### Training
- Happens in Python (usually)
- The model **learns** from labeled data
- The model’s internal parameters (“weights”) **change** during training
- Training can be slow/expensive

#### Inference
- Happens in production (Java service)
- The model is **frozen**
- You only call “predict”
- The model’s weights **do not change**
- Fast and stable

✅ In your Java service you only do **inference**.

---

### 1.3 What is preprocessing (and why it matters)
**Preprocessing** is “preparing raw inputs into the exact numeric form the model was trained on.”

Examples:
- Tabular: scaling, missing value handling, category encoding, feature ordering
- Images: resize, normalize, convert to tensor, channel order
- Text: tokenization, padding, attention masks

**Key rule:**
> Whatever preprocessing you used at training time must be identical at inference time.

There are two strategies:

#### Strategy A — Include preprocessing inside the model (recommended when possible)
You train a pipeline like:

`StandardScaler → Classifier`

Then export the entire pipeline to ONNX.

✅ Java can send “raw” numeric features; the ONNX graph performs scaling internally.

#### Strategy B — Reimplement preprocessing in Java (sometimes required)
Common for text tokenizers, image decoding, custom logic, etc.

✅ Works for anything  
⚠️ Must match training exactly, or accuracy drops.

---

### 1.4 What is ONNX (simple)
**ONNX** is a portable file format for ML models (like a “PDF for models”).

- You train in Python (scikit-learn / TensorFlow / PyTorch)
- Export a frozen `.onnx` file
- Run it in other languages (Java, C#, C++, etc.) using **ONNX Runtime**

**Important terminology:**
- **ONNX** = model file format
- **ONNX Runtime** = engine that runs `.onnx` models

---

### 1.5 “Model contract” (input/output must match)
Every exported ONNX model has a contract:

- **Input name** (string)
- **Input type** (usually float32)
- **Input shape** (e.g., `[batch, features]`)
- **Output name(s)** (like `label`, `probabilities`)
- **Output types/shapes**

Your Java code must obey this contract exactly.

---

## 2) Full Example: Iris classifier (Python → ONNX → Spring Boot)

### What we will build
- A Python script that trains a model and exports `iris_lr.onnx`
- A Spring Boot app that loads `iris_lr.onnx` and exposes:
  - `POST /api/predict`

---

## 3) Step-by-step: Train + export model in Python

### 3.1 Create a Python environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install scikit-learn numpy onnx onnxruntime skl2onnx
````

### 3.2 Train a model with preprocessing included (Pipeline)

**Why Pipeline?** Because it ensures preprocessing is consistent and exportable.

Create `train_export.py`:

```python
import numpy as np
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def main():
    # 1) Load data
    X, y = load_iris(return_X_y=True)

    # 2) Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3) Build pipeline: preprocessing + model
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    # 4) Train
    pipe.fit(X_train, y_train)

    # 5) Evaluate
    acc = pipe.score(X_test, y_test)
    print(f"Test Accuracy: {acc*100:.2f}%")

    # 6) Export to ONNX
    # Input is float tensor with shape [N,4]
    initial_types = [("float_input", FloatTensorType([None, 4]))]

    # IMPORTANT: zipmap must be a dict, not a set
    # zipmap=False => probabilities become numeric tensor output
    options = {
        id(pipe.named_steps["clf"]): {"zipmap": False}
    }

    onnx_model = convert_sklearn(pipe, initial_types=initial_types, options=options)

    onnx_path = "iris_lr.onnx"
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    print(f"Saved onnx model to {onnx_path}")

    # 7) Sanity check outputs and inference
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    print("Input names:", [i.name for i in sess.get_inputs()])
    print("Output names:", [o.name for o in sess.get_outputs()])

    x0 = X_test[:1].astype(np.float32)
    outputs = sess.run(None, {sess.get_inputs()[0].name: x0})
    print("Outputs:", outputs)


if __name__ == "__main__":
    main()
```

Run it:

```bash
python train_export.py
```

You should see something like:

* Good accuracy
* Model saved: `iris_lr.onnx`
* Outputs contain:

    * `label`
    * `probabilities`

✅ If you see `['label', 'probabilities']`, you’re ready for Java.

---

## 4) Step-by-step: Spring Boot Java inference service

### 4.1 Create Spring Boot project

* Spring Web dependency
* Java 17+ (you used Java 21, that’s fine)

### 4.2 Add ONNX Runtime dependency (Maven)

In `pom.xml`:

```xml
<dependency>
  <groupId>com.microsoft.onnxruntime</groupId>
  <artifactId>onnxruntime</artifactId>
  <version>1.24.1</version>
</dependency>
```

### 4.3 Put the ONNX model into resources

Copy `iris_lr.onnx` to:

```
src/main/resources/model/iris_lr.onnx
```

---

## 5) The “7-step mental checklist” for Java ONNX inference

You can memorize this for every project:

### Startup (ONCE)

1. Create **OrtEnvironment** (one per JVM)
2. Load model file path (resource → temp file if needed)
3. Create **OrtSession** (one per model)
4. Read input/output names (contract)

### Per request (EVERY call)

5. Build input array with correct shape/type
6. Create OnnxTensor + `session.run()`
7. Read outputs + return response

And always:

* close tensors/results (avoid native memory leaks)
* close session on shutdown

---

## 6) IrisOnnxService (full code)

This service:

* Loads model once at startup (`@PostConstruct`)
* Runs inference on every request
* Returns class + probabilities
* Handles resources safely

```java
package com.ps.onnxtestspringruntime.service;

import ai.onnxruntime.*;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import org.springframework.core.io.ClassPathResource;
import org.springframework.stereotype.Service;

import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;

@Service
public class IrisOnnxService {

    // Step 1: Environment (once)
    private final OrtEnvironment env = OrtEnvironment.getEnvironment();

    // Step 3: Session (once)
    private OrtSession session;

    // Step 4: Contract names (once)
    private String inputName;
    private String outputLabelName;
    private String outputProbName;

    private static final String[] IRIS_NAMES = {"setosa", "versicolor", "virginica"};

    @PostConstruct
    public void init() throws Exception {
        // Step 2: Load model from resources into a temp file
        ClassPathResource resource = new ClassPathResource("model/iris_lr.onnx");
        Path tmp = Files.createTempFile("iris_lr", ".onnx");
        tmp.toFile().deleteOnExit();

        try (InputStream is = resource.getInputStream()) {
            Files.copy(is, tmp, StandardCopyOption.REPLACE_EXISTING);
        }

        // Step 3: Create session
        session = env.createSession(tmp.toString(), new OrtSession.SessionOptions());

        // Step 4: Read input name (safer than hardcoding)
        inputName = session.getInputNames().iterator().next();

        // Output names from our model: label + probabilities
        outputLabelName = session.getOutputNames().stream()
                .filter(n -> n.toLowerCase().contains("label"))
                .findFirst()
                .orElseThrow(() -> new IllegalStateException("No label output found"));

        // IMPORTANT: must match "probabilities" (not "probs")
        outputProbName = session.getOutputNames().stream()
                .filter(n -> n.toLowerCase().contains("prob"))
                .findFirst()
                .orElse(null);

        System.out.println("ONNX input: " + inputName);
        System.out.println("ONNX outputs: " + session.getOutputNames());
    }

    public Result predict(float sl, float sw, float pl, float pw) throws OrtException {
        // Step 5: Create input with batch dimension [1,4]
        float[][] input = new float[][]{{sl, sw, pl, pw}};

        // Step 6: Create tensor + run session
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, input)) {
            Map<String, OnnxTensor> inputs = new LinkedHashMap<>();
            inputs.put(inputName, tensor);

            try (OrtSession.Result results = session.run(inputs)) {

                // Step 7a: Read label output
                Optional<OnnxValue> labelValOpt = results.get(outputLabelName);
                if (labelValOpt.isEmpty()) {
                    throw new OrtException("No label output found for: " + outputLabelName);
                }

                long[] labelArr = (long[]) ((OnnxTensor) labelValOpt.get()).getValue();
                long classId = labelArr[0];

                // Step 7b: Read probabilities output
                float[] probsFlat = null;
                if (outputProbName != null) {
                    Optional<OnnxValue> probValOpt = results.get(outputProbName);
                    if (probValOpt.isPresent()) {
                        float[][] prob2d = (float[][]) ((OnnxTensor) probValOpt.get()).getValue();
                        probsFlat = prob2d[0];
                    }
                }

                String className = (classId >= 0 && classId < IRIS_NAMES.length)
                        ? IRIS_NAMES[(int) classId]
                        : "unknown";

                return new Result(classId, className, probsFlat);
            }
        }
    }

    public record Result(long classId, String className, float[] probabilities) {}

    @PreDestroy
    public void shutdown() throws Exception {
        if (session != null) session.close();
    }
}
```

---

## 7) Controller: expose /api/predict

```java
package com.ps.onnxtestspringruntime.controller;

import com.ps.onnxtestspringruntime.service.IrisOnnxService;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api")
public class PredictController {

    private final IrisOnnxService service;

    public PredictController(IrisOnnxService service) {
        this.service = service;
    }

    @PostMapping("/predict")
    public PredictResponse predict(@RequestBody PredictRequest req) throws Exception {
        var result = service.predict(req.sepalLength, req.sepalWidth, req.petalLength, req.petalWidth);
        return new PredictResponse(result.classId(), result.className(), result.probabilities());
    }

    public static record PredictRequest(float sepalLength, float sepalWidth, float petalLength, float petalWidth) {}
    public static record PredictResponse(long classId, String className, float[] probabilities) {}
}
```

---

## 8) Test the API

Run Spring Boot, then:

```bash
curl -X POST http://localhost:8080/api/predict \
  -H "Content-Type: application/json" \
  -d '{"sepalLength":5.1,"sepalWidth":3.5,"petalLength":1.4,"petalWidth":0.2}'
```

Example output:

```json
{
  "classId": 0,
  "className": "setosa",
  "probabilities": [0.98, 0.02, 0.00]
}
```

---

## 9) “What happened” (explain the whole pipeline plainly)

### During training (Python)

1. You loaded Iris data
2. You split train/test
3. You created a Pipeline:

    * `StandardScaler`: learns mean/std from training data
    * `LogisticRegression`: learns weights to separate classes
4. You trained and checked accuracy

### During export (Python)

1. You declared ONNX input contract: float tensor `[None, 4]`
2. You converted the **pipeline** to ONNX
3. You disabled zipmap so probabilities are numeric tensors
4. You saved `.onnx`

### During inference (Java)

1. Spring Boot starts
2. `IrisOnnxService.init()` runs:

    * loads ONNX file
    * creates session
    * reads input/output names
3. Request comes in:

    * you build `[1,4]` float array
    * create tensor
    * call `session.run()`
4. ONNX graph does:

    * scaling (StandardScaler) internally
    * logistic regression
    * outputs label + probabilities
5. Java extracts outputs and returns JSON

---

## 10) Common mistakes (and how to avoid them)

### Mistake A: Wrong ONNX output name matching (you hit this)

Model output was `"probabilities"` but code searched `"probs"` → not found → null.

✅ Fix: search `"prob"` or explicitly `"probabilities"`.

### Mistake B: Wrong options dict in skl2onnx

You must use:

```python
{"zipmap": False}
```

Not:

```python
{"zipmap", False}  # this is a set -> error
```

### Mistake C: Input type mismatch (float32 matters)

ONNX often expects float32. In Python you used:

```python
astype(np.float32)
```

In Java:

* Use `float` not `double`
* Use `float[][]`

### Mistake D: Forgetting batch dimension

Model expects `[N,4]`.
If you send `[4]`, it can fail or behave unexpectedly.

✅ Always send `[1,4]` for single prediction.

### Mistake E: Preprocessing mismatch

If your model was trained on scaled inputs but Java sends raw inputs, accuracy drops.

✅ Export pipeline including preprocessing when possible.

### Mistake F: Native ONNX Runtime DLL/SO issues

On Windows, ONNX Runtime loads a native DLL at runtime.
If you see `UnsatisfiedLinkError`, check:

* 64-bit Java
* VC++ redistributable installed
* CPU supports required instruction set
* environment allows DLL load from temp folder

---

## 11) Best practices / recommendations (for future work)

### 11.1 Always define a “feature contract”

Write down (in code comments or a README):

* feature names
* order
* dtype
* shape
* preprocessing

Example (Iris):

1. sepalLength (float)
2. sepalWidth (float)
3. petalLength (float)
4. petalWidth (float)
   Shape: `[1,4]` float32

### 11.2 Export preprocessing into ONNX when possible

* scikit-learn Pipeline is perfect for this
* reduces Java bugs

### 11.3 Log model IO names once at startup

Print:

* input names
* output names
  This prevents “silent null” issues.

### 11.4 Validate with Python ONNX Runtime first

Before Java integration:

* load the ONNX file in Python
* print names
* run a sample
  If it fails in Python, don’t move to Java yet.

### 11.5 Decide architecture honestly (ONNX-in-Java vs Python service)

Choose ONNX-in-Java when:

* simple preprocessing
* need minimal latency
* want one deployment unit

Choose Python service when:

* complex preprocessing (tokenizers, OpenCV, etc.)
* need GPU
* rapid iteration without redeploying Java

### 11.6 Version your models

Store:

* `iris_lr_v1.onnx`
* `iris_lr_v2.onnx`
  Keep the training script + requirements next to it.

---

## 12) Your reusable “ONNX inference template” (copy-paste checklist)

**Startup**

* [ ] Create `OrtEnvironment` (once)
* [ ] Load `.onnx` from resources to a real file path (temp file if needed)
* [ ] Create `OrtSession`
* [ ] Read input/output names
* [ ] Log names

**Per request**

* [ ] Build input array with batch dimension
* [ ] Create `OnnxTensor`
* [ ] Run `session.run(inputs)`
* [ ] Extract outputs (cast to correct types)
* [ ] Return response
* [ ] Close tensor and results

**Shutdown**

* [ ] Close session

---

## Final note

If you follow this guide as a template:

* you can export many “tabular” and “standard ML” models from Python
* and serve them safely from a Spring Boot inference service.

When you move to images/text, the only extra work is:

* implementing preprocessing correctly (or embedding it into the ONNX graph if possible)

That’s the whole playbook.

```
::contentReference[oaicite:0]{index=0}
```
