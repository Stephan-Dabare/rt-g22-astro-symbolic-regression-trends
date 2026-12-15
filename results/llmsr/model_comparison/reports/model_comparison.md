# LLM Symbolic Regression Model Comparison

## 1. Experiment Configuration

- Date: 2026-12-14T19:16:45
- Dataset: Newton's Law
- Seeds: 1
- Iterations per seed: 10
- Samples per prompt: 4
- Quick mode: True
- Request timeout: 120 seconds
- Missing models: None

## 2. Model Summary

```
   model  n_seeds  recovery_rate  mean_nmse  mean_extrapolation_nmse  mean_complexity  mean_runtime_s  mean_G_error_pct  mean_successful_extractions  mean_response_length  mean_think_length verdict
    qwen        1            1.0   0.000007                 0.000009             11.0       76.153672          0.106865                         40.0               136.075                0.0    BEST
deepseek        1            1.0   0.000008                 0.000010              7.0     1757.149393          0.678661                          3.0                79.500                0.0    BEST
   llama        1            0.0   1.001588                 1.008754              1.0      166.578129         99.976602                          6.0               720.475                0.0    POOR
```

## 3. Per-Seed Results

```
   model  seed  recovered     nmse        r2  extrapolation_nmse  complexity   runtime_s  G_relative_error_pct
    qwen     0       True 0.000007  0.999993            0.000009          11   76.153672              0.106865
   llama     0      False 1.001588 -0.001588            1.008754           1  166.578129             99.976602
deepseek     0       True 0.000008  0.999992            0.000010           7 1757.149393              0.678661
```

## 4. Response Characteristics

```
   model  mean_response_length  mean_think_length  successful_extractions  total_llm_calls
    qwen               136.075                0.0                      40               40
   llama               720.475                0.0                       6               40
deepseek                79.500                0.0                       3               40
```

## 5. Extraction Rates

```
   model  successful_extractions  total_llm_calls  extraction_rate
deepseek                       3               40            0.075
   llama                       6               40            0.150
    qwen                      40               40            1.000
```

## 6. DeepSeek vs Qwen

- DeepSeek mean NMSE: 8.20933e-06
- Qwen mean NMSE: 6.67224e-06
- DeepSeek mean response length: 79.50
- Qwen mean response length: 136.07

## 7. Interpretation and Verdict

Based on recovery rate, NMSE and runtime, qwen ranks first in this experiment. This result is limited to the tested dataset, model versions, seeds and experiment settings.

**Warning:** Quick mode uses a reduced experiment. Its in-sample diagnostic NMSE must not be compared directly with full-mode cross-validation NMSE.