# Results

## Dataset

- Dataset: `data/finance_corpus.txt`
- Tiny Shakespeare: Not used
- Number of characters: 260,499
- Vocabulary size: 28

## Training Configuration

The model was trained with the following command:

```bash
python train.py \
  --data_path data/finance_corpus.txt \
  --max_iters 1200 \
  --eval_interval 300 \
  --n_embd 32 \
  --n_layer 1 \
  --n_head 4 \
  --block_size 32 \
  --batch_size 64 \
  --learning_rate 1e-3
```

## Final Metrics

- Final train loss: 0.6301
- Final validation loss: 0.3311

## Training Log

```csv
step,train_loss,val_loss
1,3.332920551300049,3.2944970926350767
300,1.6000571250915527,1.4779792740948485
600,0.9601762890815735,0.6458140699841557
900,0.7065399885177612,0.42363744899307315
1200,0.6301250457763672,0.33111709949448226
```

## Generated Sample

```text
in finance and artificial inteligence corrpus prepared for a github repository.
the result section reports training loss validation loss a losss curve a checture neports training masked self attention and feed forward layers.
training reduces cros entropy los.
the down the model assigns hedguage modeling in pytorch.
financial engineering more stable.
the goal is educational ylos.
the ducation and arted text from the training masked self attention and feed forward layer normalization make training masked self attention and feed forward layer normalization make training more stable.
the goal is educational views en embedding masked self attention and feed forward layer normalization make training masked
```

## Interpretation

The loss decreased from the initial level to the final level, which means the model became better at predicting the next character in the finance corpus.  
The generated sample is not perfect because this is a very small character-level GPT model, but it reflects repeated patterns from the finance/artificial-intelligence dataset.
