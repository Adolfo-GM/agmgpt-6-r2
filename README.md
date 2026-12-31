<h1 id="agmgpt-6-r2"><img src="docs/images/banner.png" alt="AgmGPT-6-r2"></h1>

<img src="r2/ui/badge.svg" alt="AGM crescent moon" align="right" width="72">

AGM is a **33.6M-parameter looped transformer** trained from scratch for short conversations. It gets 12 layers of depth from 8 blocks by running the middle four twice. You can chat with AGM locally on a CPU or a CUDA GPU.

[**Download code and weights**](https://github.com/Adolfo-GM/agmgpt-6-r2/releases/download/v1.0.0/agmgpt-6-r2.zip) · [Weights only](https://github.com/Adolfo-GM/agmgpt-6-r2/releases/download/v1.0.0/AgmGPT-6-r2.pt) · [System card](#system-card) · [Training guide](TRAINING.md)

## Chat

Extract the ZIP or clone this repository. Open a terminal in the folder containing `server.py` and use a fresh Python 3.11 or 3.12 environment.

```sh
python -m pip install -r requirements.txt
python server.py --open
```

AGM opens in your browser at [127.0.0.1:8792](http://127.0.0.1:8792/). For terminal chat, replace the second command with `python chat.py`. Type `/new` to start over or `/exit` to quit.

The ZIP includes the 128 MiB checkpoint. If you cloned the repository, AGM downloads and verifies it on first launch. Add `--offline` to either chat command to skip downloads.

In the browser, choose **Game idea**, then ask “What should I call it?”

| New chat | AGM pitches *Trash Treasure* |
| :---: | :---: |
| [![AGM’s new chat screen with a message box and four suggested prompts](docs/images/new-chat.jpg)](docs/images/new-chat.jpg) | [![AGM suggests a raccoon adventure in a city of clouds, names the game and suggests a second game](docs/images/conversation.jpg)](docs/images/conversation.jpg) |

To keep a conversation, click the history icon and choose **Save this chat** before you reload or close the tab.

## Verbatim examples

The browser samples replies by default. Turn off sampling and AGM suggests a tiny ghost for the same game prompt.

```sh
python chat.py --device cpu --temperature 0 --prompt "Give me a game idea"
```

Each reply below came from a fresh CPU chat at temperature zero.

| You | AGM |
| --- | --- |
| Give me a game idea | You're a tiny ghost rearranging furniture to help a sleepy human find their keys. |
| What should I draw? | How about a penguin chasing a paper airplane on a runaway train? |
| Tell me a joke. | I told a joke about a circle. There was no point. |
| Why is the sky blue? | Air scatters the blue part of sunlight more than the red part. That scattered blue light reaches your eyes from all over the sky. |

## Architecture

For each token, [AGM](r2/model.py) runs two input blocks, makes two passes through four shared blocks, then runs two output blocks.

The two passes share weights and keep separate attention caches. Before the second pass, AGM adds back the output of the input blocks, scaled by a learned weight for each channel.

Each block has a hidden width of 512, 8 attention heads and rotary position embeddings. The [BPE tokenizer](data/r2/tokenizer.json) has a vocabulary of 8,192 tokens.

Your message, recent turns and AGM’s reply share a **1,024-token context window**. AGM drops the oldest turns first. Lowering the reply limit leaves more room for earlier messages.

## Training

AGM processed 1.01 billion tokens during pretraining and another 333 million across [nine stages of supervised fine-tuning](out-r2/AgmGPT-6-r2.json).

The [CPU demo](TRAINING.md#try-the-pipeline-on-cpu) runs one step of pretraining and one step of fine-tuning. With [your own data](TRAINING.md#use-your-own-data), you can train from scratch or fine-tune the released weights.

## System card

<p align="center">
  <a href="https://raw.githubusercontent.com/Adolfo-GM/agmgpt-6-r2/main/docs/images/system-card.png">
    <img src="docs/images/system-card.png" width="672" alt="AgmGPT-6-r2 system card. The model has 33,555,968 parameters, a 1,024-token context window and an 8,192-token BPE vocabulary. Four of its eight blocks run twice for 12 effective layers. Training processed 1,339,962,921 tokens, including 1,007,222,784 in pretraining and 332,740,137 in fine-tuning.">
  </a>
</p>

## License

The [Apache License 2.0](LICENSE) covers the code, tokenizer, artwork and model weights. See [NOTICE](NOTICE) for credits and bundled licenses.
