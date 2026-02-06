package com.ps.onnxtestspringruntime.DTO;

public class PredictResponse
{
    public long classId;
    public String className;
    public float[] probabilities;

    public PredictResponse(long classId, String className, float[] probabilities) {
        this.classId = classId;
        this.className = className;
        this.probabilities = probabilities;
    }
}
