# Training agmgpt-6-r2

The release contains the PyTorch pretrainer, supervised trainer, sampler, tokenizer and inference checkpoint. The training data and optimizer states stay separate. You can train on your own files using the same model and objectives. The examples below do not reproduce the original corpus or its exact weights.

## Try the pipeline on CPU

From a clean checkout, install `requirements.txt`. These commands use generated test inputs and make one update in each stage. The resulting checkpoints only demonstrate the training pipeline.

```sh
python -m r2.prepare --demo
python -m r2.train --device cpu --steps 1 --accum 1 --sub 2
python -m r2.finetune --device cpu --plan chat --input out-r2/pretrain.pt --tokens 200 --area 1024 --accum 1
```

Run `python -m unittest discover -v` for the offline tests. For a different dataset, use a fresh working directory. The trainer guards against overwriting existing resume files.

## Use your own data

Put UTF-8 prose in `prose.txt`, one document per line. Use at least 6,402 encoded tokens. Put complete conversations in `chats.jsonl`, one JSON object per line. Both forms below work. Use at least two distinct opening questions and many more for real training.

```jsonl
{"user":"What color is the kite?","reply":"The kite is green."}
{"messages":[{"role":"user","content":"My dog is called Nori."},{"role":"assistant","content":"What does Nori like to do?"},{"role":"user","content":"Swim. What's my dog's name?"},{"role":"assistant","content":"Nori."}]}
```

The builder uses the bundled tokenizer. Each chat must fit in 1,025 tokens including role and turn markers. It splits by normalized first question and reserves roughly 1/32 for validation. For prose it reserves the last 1%, with a minimum of 257 tokens. It writes the prepared data under `data/r2/prepared/`.

```sh
python -m r2.prepare --text prose.txt --chats chats.jsonl
python -m r2.train --seconds 18000
python -m r2.finetune --plan instruct --input out-r2/pretrain.pt --tokens 1000000
python server.py --checkpoint out-r2/instruct-best.pt --open
```

To **continue from the released model**, prepare chats and run the following instead of pretraining. Use an installed CUDA build of PyTorch on a BF16-capable GPU for larger runs. CPU works for testing.

```sh
python -m r2.weights
python -m r2.finetune --plan chat --tag my-chat --input out-r2/AgmGPT-6-r2.pt --tokens 100000 --lr 0.00003
python chat.py --checkpoint out-r2/my-chat-best.pt
```

- `--text` and `--chats` also work separately. The former supplies pretraining, the latter supplies supervised fine-tuning.
- `--chats` defaults to the `custom` stream. For multiple sources use e.g. `--chats custom=chat.jsonl --chats short=short.jsonl`. The original [stage mixes](r2/finetune.py) select available sources by name. Pass `--weights mix.json` to override the mix with positive relative shares, for example `{"custom": 3, "short": 1}`.
- Pretraining uses 6,144-token chunks, increasing sequence lengths from 256 to 1,024. Unavailable chat streams contribute their share to plain text. Supervised training groups complete conversations by length, masks user and padding tokens, and learns assistant text and end-of-turn tokens.
- Create an empty `STOP-R2` file at the project root to stop cleanly. Wait for the save, remove that flag and repeat the command with `--resume`. Keep the data, plan and batch settings unchanged. `--steps` is a total pretraining step cap. `--seconds` grants a new time budget.
- `out-r2/` holds checkpoints. The `-resume.pt` files also contain AdamW and sampler state. `runs-r2/` holds metrics. The default release filename is reserved for the downloaded weights.

## Original run

The model has 33,555,968 parameters. The selected run processed 1,007,222,784 positions in pretraining and 332,740,137 in supervised tuning, including repeated examples. Of those supervised positions, 206,806,517 contributed to the assistant objective. The optimizer was AdamW with gradient clipping and BF16 mixed precision. The selected stages were instruct, lessons, chat, transfer, social, boost, bridge, workshop and finish. See the [checkpoint manifest](out-r2/AgmGPT-6-r2.json) for step counts and SHA-256 hashes.

Prose came from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) and [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). Conversation sources included earlier AGM training corpora, original exercises, [Smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), [multi-turn-conversation-50000x](https://huggingface.co/datasets/kth8/multi-turn-conversation-50000x), [Simple Everyday Conversations](https://huggingface.co/datasets/AIMadeSimpleResearch/simple-everyday-conversations) and [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1). Reading exercises used filtered and reformatted passages from the training split of [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) by Rajpurkar et al. ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). Each source retains its own terms.
