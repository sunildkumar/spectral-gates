# Worst off-diagonal regressions

Five lowest selected-minus-own-base cells for each size/method, with inherited conditional paired destination-group intervals (pp). This table does not rank or reselect checkpoints.

| Size | Method | Source → destination | Δ base | Paired 95% interval | Groups |
|---|---|---|---:|---|---:|
| 0.6B | independent | counterfact → bios_profession | -66.550 | [-68.400, -64.808] | 2864 |
| 0.6B | independent | wikidataqa → bios_profession | -15.556 | [-16.934, -14.211] | 2864 |
| 0.6B | independent | bios_profession → bios_gender | -13.921 | [-15.871, -12.004] | 5945 |
| 0.6B | independent | bios_profession → epistemic | -11.667 | [-19.333, -4.000] | 300 |
| 0.6B | independent | bios_profession → wikidataqa | -11.206 | [-13.014, -9.574] | 2820 |
| 0.6B | cutoff | bios_gender → bios_profession | -12.347 | [-13.688, -10.999] | 2864 |
| 0.6B | cutoff | epistemic → bios_gender | -11.113 | [-12.021, -10.227] | 5945 |
| 0.6B | cutoff | hotpotqa → bios_profession | -10.987 | [-12.173, -9.672] | 2864 |
| 0.6B | cutoff | epistemic → wikidataqa | -7.943 | [-9.397, -6.560] | 2820 |
| 0.6B | cutoff | counterfact → truthfulqa | -7.847 | [-13.715, -2.221] | 124 |
| 0.6B | lora | counterfact → bios_profession | -57.935 | [-59.854, -56.085] | 2864 |
| 0.6B | lora | counterfact → bios_gender | -15.047 | [-16.014, -14.072] | 5945 |
| 0.6B | lora | bios_gender → epistemic | -11.000 | [-18.667, -3.325] | 300 |
| 0.6B | lora | fever → epistemic | -11.000 | [-18.667, -3.333] | 300 |
| 0.6B | lora | counterfact → epistemic | -9.000 | [-16.667, -1.333] | 300 |
| 1.7B | independent | counterfact → bios_profession | -29.229 | [-31.220, -27.270] | 2864 |
| 1.7B | independent | bios_profession → wikidataqa | -17.270 | [-19.221, -15.389] | 2820 |
| 1.7B | independent | counterfact → epistemic | -15.333 | [-19.667, -11.000] | 300 |
| 1.7B | independent | bios_profession → truthfulqa | -11.040 | [-17.302, -4.912] | 124 |
| 1.7B | independent | fever → epistemic | -10.667 | [-14.342, -7.325] | 300 |
| 1.7B | cutoff | fever → wikidataqa | -19.504 | [-21.312, -17.660] | 2820 |
| 1.7B | cutoff | counterfact → bios_gender | -18.763 | [-19.781, -17.745] | 5945 |
| 1.7B | cutoff | fever → bios_gender | -11.802 | [-12.683, -11.006] | 5945 |
| 1.7B | cutoff | bios_gender → bios_profession | -11.789 | [-13.128, -10.498] | 2864 |
| 1.7B | cutoff | wikidataqa → truthfulqa | -9.053 | [-14.981, -3.235] | 124 |
| 1.7B | lora | counterfact → bios_profession | -41.786 | [-43.645, -39.895] | 2864 |
| 1.7B | lora | counterfact → epistemic | -15.000 | [-19.333, -10.667] | 300 |
| 1.7B | lora | bios_profession → epistemic | -12.667 | [-16.667, -8.667] | 300 |
| 1.7B | lora | fever → epistemic | -10.000 | [-13.667, -6.333] | 300 |
| 1.7B | lora | wikidataqa → epistemic | -9.000 | [-12.667, -5.667] | 300 |
| 4B | independent | counterfact → bios_profession | -19.079 | [-20.775, -17.405] | 2864 |
| 4B | independent | bios_gender → epistemic | -16.667 | [-21.000, -12.333] | 300 |
| 4B | independent | bios_profession → truthfulqa | -16.102 | [-22.102, -10.384] | 124 |
| 4B | independent | truthfulqa → fever | -15.275 | [-17.464, -13.187] | 1964 |
| 4B | independent | fever → epistemic | -13.667 | [-17.667, -9.667] | 300 |
| 4B | cutoff | epistemic → fever | -22.352 | [-24.796, -19.959] | 1964 |
| 4B | cutoff | bios_profession → epistemic | -17.667 | [-22.000, -13.333] | 300 |
| 4B | cutoff | wikidataqa → epistemic | -16.667 | [-21.000, -12.667] | 300 |
| 4B | cutoff | bios_profession → wikidataqa | -16.418 | [-18.298, -14.468] | 2820 |
| 4B | cutoff | epistemic → wikidataqa | -15.816 | [-17.766, -13.865] | 2820 |
| 4B | lora | counterfact → bios_profession | -28.462 | [-30.377, -26.550] | 2864 |
| 4B | lora | counterfact → epistemic | -16.333 | [-20.667, -12.325] | 300 |
| 4B | lora | wikidataqa → epistemic | -15.667 | [-20.000, -11.667] | 300 |
| 4B | lora | fever → epistemic | -14.000 | [-18.000, -10.333] | 300 |
| 4B | lora | bios_profession → truthfulqa | -13.692 | [-19.230, -8.613] | 124 |
