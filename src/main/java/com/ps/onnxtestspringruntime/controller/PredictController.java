package com.ps.onnxtestspringruntime.controller;

import com.ps.onnxtestspringruntime.DTO.PredictRequest;
import com.ps.onnxtestspringruntime.DTO.PredictResponse;
import com.ps.onnxtestspringruntime.service.IrisOnnxService;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api")
public class PredictController {

    private final IrisOnnxService service;

    public PredictController(IrisOnnxService service) {
        this.service = service;
    }

    @PostMapping("/predict")
    public PredictResponse predict(@RequestBody PredictRequest req) throws Exception {
        var r = service.predict(req.sepalLength, req.sepalWidth, req.petalLength, req.petalWidth);
        return new PredictResponse(r.classId(), r.className(), r.probsFlat());
    }
}
