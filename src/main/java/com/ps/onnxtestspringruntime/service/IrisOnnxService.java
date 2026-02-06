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
public class IrisOnnxService
{

    private final OrtEnvironment env = OrtEnvironment.getEnvironment();
    private OrtSession session;

    private String inputName;
    private String outputLabelName;
    private String outputProbName;


    private static final String[] IRIS_NAMES = {"setosa","versicolor","virginica"};

    @PostConstruct
    public void init() throws Exception
    {

        //Load the model from classspath into tem file (works inside a fat jar)
        ClassPathResource resource = new ClassPathResource("model/iris_lr.onnx");
        Path tmp = Files.createTempFile("iris_lr", ".onnx");
        tmp.toFile();

        try(InputStream is = resource.getInputStream())
        {
            Files.copy(is, tmp, StandardCopyOption.REPLACE_EXISTING);
        }

        session = env.createSession(tmp.toString(),new OrtSession.SessionOptions());

        //Names are based on what we used in python conversion "float input"
        inputName = session.getInputNames().iterator().next();

        //Try to fin likely outputs by name

        outputLabelName = session.getOutputNames().stream()
                .filter(n -> n.toLowerCase().contains("label"))
                .findFirst().orElse(session.getOutputNames().iterator().next());


        outputProbName = session.getOutputNames().stream()
                .filter(n -> n.toLowerCase().contains("prob"))
                .findFirst().orElse(null);


    }


    public Result predict(float sl, float sw, float pl, float pw) throws OrtException {
        float[][] input = new float[][]{{sl, sw, pl, pw}};


        try (OnnxTensor tensor = OnnxTensor.createTensor(env, input))
        {
            Map<String, OnnxTensor> inputs = new LinkedHashMap<>();
            inputs.put(inputName, tensor);

            try(OrtSession.Result results = session.run(inputs))
            {
                Optional<OnnxValue> labelValOpt = results.get(outputLabelName);
                if(labelValOpt.isEmpty())
                    throw new OrtException("No label found for " + outputLabelName);


                long [] labelArr = (long[]) ((OnnxTensor ) labelValOpt.get()).getValue();
                long classId = labelArr[0];

                //Read Probs if present

                float[] probsFlat = null;
                if(outputProbName != null)
                {
                    Optional<OnnxValue> probValOpt = results.get(outputProbName);
                    if (probValOpt.isPresent()) {
                        float[][] prob2d = (float[][]) ((OnnxTensor) probValOpt.get()).getValue();
                        probsFlat = prob2d[0];
                    }
                }


                String className = (classId >= 0 && classId < IRIS_NAMES.length)?IRIS_NAMES[(int) classId] : "unknown";

                return new Result(classId, className, probsFlat);
            }
        }
    }

    public record Result(long classId, String className, float[] probsFlat){};


    @PreDestroy
    public void shutdown() throws Exception
    {
        if(session != null)
            session.close();
    }
}
