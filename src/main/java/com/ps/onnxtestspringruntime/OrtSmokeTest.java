package com.ps.onnxtestspringruntime;

import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

public class OrtSmokeTest {
    public static void main(String[] args) throws OrtException {

        System.setProperty("onnxruntime.native.debug", "true");
        ai.onnxruntime.OrtEnvironment env =
                ai.onnxruntime.OrtEnvironment.getEnvironment();

        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.disablePerSessionThreads();
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT);
        System.out.println("ONNX Runtime loaded successfully");
    }
}
