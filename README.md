# Algebraic Decoy Recovery



The script trains logistic-regression models for clients, constructs a shuffled list containing genuine pairwise model averages, total average and decoys (ADFL's broadcasted list), then attempts to recover the hidden client models using only algebraic relationshipts between them. It verifies candidate models by checking all pairwise averages and the total average against entries in the broadcast list (just for testing the accuracy of reconstruction, knowing real models is not needed for the attack). The decoys are picked to be similar to real models in terms of cosine and norm, since if they aren't similar, finding real models becomes easier with a preselection using cosine similarity clustering,then running the same attack on a smaller list

- 10, 20, and 40 clients
- Float32 and float64 precision
- cosine and norm similar decoys
- Recovery and false-model counts
- Pairwise and overall-average verification

## Requirements

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

## Run


```bash
python3 algebraic_decoy_recovery.py
```

The script prints each experiment result to the terminal and writes the complete results to:

```text
algebraic_decoy_recovery_results.json
```

