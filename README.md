# ONNX Iris Inference Spring Boot Project

Alright, so this project is basically a simple end-to-end example of how you take a machine learning model that you trained in Python, freeze it into ONNX format, and then run inference on it inside a Spring Boot application.

The model used here is the Iris dataset example. It is a multiclass Logistic Regression model, and the important part is that we trained it as a scikit-learn Pipeline:

StandardScaler -> LogisticRegression

So the scaling part (preprocessing) is not something we manually do in Java. It is already inside the ONNX graph, because we exported the whole pipeline.

This project is meant for backend developers. It does not assume you know ML. The only thing you need to understand is: inputs must match what the model expects, and then the model gives outputs back.

## What this project does

1. Loads the ONNX model file at startup (from resources).
2. Creates an ONNX Runtime environment and session once.
3. Exposes one REST endpoint.
4. Receives four float values (the Iris features).
5. Runs ONNX inference.
6. Returns:
   - classId
   - className
   - probabilities

That is it. No training inside Java. Just inference.

## Folder structure (important files)

src/main/resources/model/iris_lr.onnx
This is the ONNX model that was exported from Python.

src/main/java/.../service/IrisOnnxService.java
This is the core inference service. It loads the model, creates tensors, runs session.run(), reads outputs.

src/main/java/.../controller/PredictController.java
This exposes the REST API endpoint and returns JSON.

If you want the full detailed explanation of every concept and every step from training -> export -> inference, look at:
![Guide to Inference on Java](GuideToONNXInferenceonJava.md)
That file contains the full guide and the “why” behind everything.

This README is only meant to tell you what is going on and how to run it.

## How to run

Requirements:
- Java 17+ (I used Java 21)
- Maven
- ONNX Runtime dependency is already in pom.xml
- On Windows: you usually need Microsoft Visual C++ Redistributable installed (because ORT loads a native DLL)

Steps:

1) Build and run Spring Boot
mvn spring-boot:run

Or run the main class from your IDE.

2) Call the API

POST http://localhost:8080/api/predict
Content-Type: application/json

Body example:
{
  "sepalLength": 5.1,
  "sepalWidth": 3.5,
  "petalLength": 1.4,
  "petalWidth": 0.2
}

Expected response shape:
{
  "classId": 0,
  "className": "setosa",
  "probabilities": [ ... three values ... ]
}

## Key things to not mess up (the stuff that causes most bugs)

Input type and shape:
- The ONNX model expects floats, not doubles.
- The ONNX model expects a batch dimension.
- In Java we build a float[][] with shape [1,4].

Input order:
- sepalLength
- sepalWidth
- petalLength
- petalWidth

If you change the order, the model will still run but the prediction will basically be garbage.

Preprocessing:
- This model includes StandardScaler inside the ONNX graph.
- That means Java should send raw numbers and ONNX handles scaling internally.
- If you export a model without preprocessing, then Java must do the exact same preprocessing or accuracy will drop.

Output names:
- This model outputs "label" and "probabilities".
- If your service code searches for the wrong output name, you will get null probabilities.

## If ONNX Runtime fails to start (common Windows issue)

If you see UnsatisfiedLinkError or DLL init failed, it usually means one of these:
- You are using a 32-bit JVM (use 64-bit)
- Visual C++ runtime is missing
- CPU instruction set issue (some ORT builds require AVX)
- The environment blocks loading the DLL from the temp folder

Fix the environment first. This is not a Spring issue. This is native runtime loading.

## What this project is not

- It is not a training project
- It is not a deep learning serving platform
- It is not doing GPU inference
- It is not doing automatic model reloads/versioning

It is a clean reference for: train in Python -> export ONNX -> run inference in Java.

## Where the training/export code is

The Python training + export code is not in this Spring Boot repo by default. If you have it in another repo/folder, keep it there and treat it as “model build step”.

If you want a good structure long term:
- keep training code in a separate folder/repo
- export model with version number
- copy the ONNX file into resources/model

## Next step if you want to extend this

Replace the Iris model with your own:
- Train your model in Python
- Freeze to ONNX
- Make sure you know the input tensor name, shape, dtype
- Update IrisOnnxService to match the new contract

Read ![Guide to Inference on Java](GuideToONNXInferenceonJava.md) for the full guide.
