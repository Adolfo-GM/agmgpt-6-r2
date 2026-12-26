<img src="r2/ui/badge.svg" alt="AGM crescent moon" align="right" width="84">

# agmgpt-6-r2

AGM is a **33.6M-parameter looped transformer** trained from scratch for short, local conversations. It runs on CPU or CUDA. It can repeat itself, lose context and invent facts.

[Download code + weights](https://github.com/Adolfo-GM/agmgpt-6-r2/releases/download/v1.0.0/agmgpt-6-r2.zip) · [Weights only](https://github.com/Adolfo-GM/agmgpt-6-r2/releases/download/v1.0.0/AgmGPT-6-r2.pt) · [Training guide](TRAINING.md)

## Bundled chat UI

| New chat | A conversation with AGM |
| :---: | :---: |
| [![New chat with AGM’s purple crescent moon, message box and suggested prompts](docs/images/new-chat.jpg)](docs/images/new-chat.jpg) | [![AGM suggesting a raccoon game and answering two follow-up messages](docs/images/conversation.jpg)](docs/images/conversation.jpg) |

## Chat

Extract the ZIP or clone this repo. From its root, use Python 3.11 or 3.12 in a fresh environment.

```sh
python -m pip install -r requirements.txt
python server.py --open
```

The UI runs at [127.0.0.1:8792](http://127.0.0.1:8792/). For terminal chat, run `python chat.py`. A clone downloads and verifies the 128 MiB checkpoint on first launch. The ZIP includes it. Use `--offline` to prevent downloads.

## Architecture

Two input blocks feed **four shared blocks run twice**, then two output blocks. That gives 8 unique blocks and 12 effective layers. The second pass receives a learned per-channel residual from the input stack. Each pass has its own attention cache. Width 512, 8 heads, rotary positions, 8,192 BPE tokens and a 1,024-token context. [Model code](r2/model.py)

## Verbatim examples

Each row starts a fresh CPU chat with `--temperature 0`. The browser samples replies by default.

| Input | Output |
| --- | --- |
| What should I draw? | How about a penguin chasing a paper airplane on a runaway train? |
| Give me a game idea | You're a tiny ghost rearranging furniture to help a sleepy human find their keys. |
| Tell me a joke. | I told a joke about a circle. There was no point. |
| Why is the sky blue? | Air scatters the blue part of sunlight more than the red part. That scattered blue light reaches your eyes from all over the sky. |

[Apache 2.0](LICENSE) for the code and weights. See [NOTICE](NOTICE) for credits and bundled licenses.
