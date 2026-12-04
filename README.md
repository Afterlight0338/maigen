# maigen

An automatic maimai chart generator built on a fine-tuned osu! beatmap model ([Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) v32-mini). Input is audio plus level and difficulty (and optionally an osu! map of the song for timing); output is a playable `maidata.txt` (simai).

## Disclaimer

maigen is provided **as is**, with no warranty of any kind. You are solely responsible for what you generate with it and what you do with it. Generated charts are yours, not mine: I don't claim them, review them or endorse them, and I'm not involved in any dispute about them. By using the model you agree to cover any claim against me caused by your use (indemnification, section 13 of [LICENSE-WEIGHTS](LICENSE-WEIGHTS)). See [LICENSE](LICENSE) (code) and [LICENSE-WEIGHTS](LICENSE-WEIGHTS) (model) for what you're allowed to do. If you're caught passing a generated chart off as yours, that's your problem.

Every chart maigen writes is tagged `&des=maigen (AI generated, not for public upload)`. Don't remove it.

Not affiliated with or endorsed by SEGA. maimai and its official charts belong to SEGA.

## FAQ

### Why?

> idk, bored, or for my course project

### You're killing real charters

> no im not, its ass anyways, never be able to replace real charters. i just got it barely working

### But why?

> why not?

### Can I play the charts in the real arcade?

> no. its for simulators (MajdataPlay, AstroDX). the arcade doesnt take custom charts

### Is it good?

> its playable. sounds like a novice charter. dont expect anything above that

### Why does it suck at X?

> its only been trained on a laptop 3050. no slow slides, few spins, buildups are mid, levels feel ~0.5 low

### Why do I need an osu! map?

> you dont, but timing is way better with one. without it the model guesses the bpm grid itself

### Can I upload the charts it makes?

> no. play them yourself all you want, but dont upload them to majdata or chart packs or pass them off as handmade. thats in the [weights license](LICENSE-WEIGHTS). if you show one off, keep the "(maigen)" tag in the title

### Is the training data in here?

> no

### Will you add X?

> maybe. probably not. pr it

### Fuck you for making this a thing

> i dont care? its literally made for coursework

## Model overview

- **Base:** Mapperatorinator v32-mini, encoder-decoder transformer (55.8M params), audio in as 16 kHz log-mel.
- **Vocab:** the pretrained vocab is kept whole; maimai tokens (note kinds, buttons, touch zones, slide shapes, durations, waits, level / difficulty / DX-STD conditions) are appended to the decoder embedding and output head.
- **Training:** linear probe then fine-tune (encoder frozen, new tokens learn first, then the decoder unfreezes), `torch.compile` on the decoder. Trained on one RTX 3050 laptop GPU.
- **Generation:** two-pass sampling (draft chains plan the density, the final pass follows it), plus filters that keep charts playable (no 3+ hand moments, no note on a hold's release).
- **Output:** standard `maidata.txt` for MajdataPlay, AstroDX and other simai simulators.

## Quick start

### Install

```
git clone https://github.com/OliBomby/Mapperatorinator ~/mapperatorinator
pip install -r ~/mapperatorinator/requirements.txt
pip install torch torchaudio numpy tqdm pyarrow huggingface_hub
git clone https://github.com/Afterlight0338/maigen
```

`mai.py` imports Mapperatorinator's `osuT5` code from `~/mapperatorinator`. On NixOS, `shell.nix` is the dev shell I use (the paths in it are mine, edit them).

### Download the model

```
hf download AfterlightHDHR/maigen model.pt new.json --local-dir ckpt
```

### Generate

```
# basic: Master 13, DX
python mai.py gen ckpt song.mp3 13

# Re:Master 14+
python mai.py gen ckpt song.mp3 14.7 6

# best timing: put an osu! map of the same song (.osu) next to the audio, its timing points are used for the grid
```

Arguments: `gen CKPT AUDIO LEVEL [DIFF=5] [BPM] [OUT] [DX|STD]`. LEVEL is a number (14.7 = 14+). DIFF is the simai slot (2 Basic ... 5 Master, 6 Re:Master). Without an `.osu` the model makes its own beat grid.

### Train your own

```
# your charts as DATA/official/<id>/{maidata.txt,audio.npy} (16 kHz mono int16), set DATA in mai.py
python mai.py build                          # charts -> cache.pkl
python mai.py train MINUTES [ckpt]           # Ctrl+C is safe, it saves
python mai.py eval CKPT                      # held-out metrics
python tools/score.py LABEL key=value ...    # scorecard vs real held-out Masters, key=value sets mai.GEN
```

## Generation parameters

Set in `mai.GEN` (or as `key=value` in `tools/score.py`). Main ones:

| Parameter | Default | Description |
|---|---|---|
| `temp` | 0.9 | sampling temperature for note kinds |
| `top_p` | 0.9 | nucleus sampling |
| `pos_temp` | 0.9 | temperature for where a note goes (lower = more symmetric doubles, longer trills) |
| `touch_seed` | 8.0 | boost for the first touch in a window (DX); without it touches almost never start |
| `slide` | 1.2 | odds multiplier for slides vs taps / holds / touches |
| `plan` / `plan_k` | 8 / 4 | draft chains that set density per window / candidates per window |
| `chains` | 2 | final-pass chains, keeps the one whose 1/4-beat share matches the drafts |
| `osu_plan` | 1.0 | with an `.osu` next to the audio, follow its busy / calm sections |
| `align` | 1.0 | shift the `.osu` grid onto official maimai audio alignment for the model, write the chart back on `.osu` timing |
| `copy` | 0.0 | bonus for repeating an earlier measure's pattern when the audio repeats |
| `cfg` | 1.0 | audio guidance (1 = off) |
| `grid_fit` | 0.0 | no `.osu`: straighten generated beats into BPM segments |
| `rerank_sym` / `rerank_mix` / `rerank_hands` | 0.1 / 2.0 / 1.0 | candidate scoring: off-axis doubles, note mix vs official, unplayable notes |

## Training data

Trained on ~25k maimai charts. No charts or audio are included here.

## Technical details

- **Audio:** 16 kHz mono, 16.376 s windows (2048 mel frames), peak-normalised like v32.
- **Tokenizer:** `simai.py` parses simai into notes and back (taps, holds, slides with shapes and waits, touches, breaks, EX). Slide rules follow MajdataPlay. Each note = time token (10 ms steps) + snap (beat divisor 1-16) + note tokens; doubles share a time token.
- **Window layout:** v32's own: class prefix (source, difficulty, level, DX / STD), timing tokens (beats, measures, timing points), then notes.
- **Timing:** official maimai charts sit ~8 ms after the audio attack; osu! maps of the same songs were measured 16-39 ms earlier. With an `.osu`, the model hears the grid on maimai alignment and the chart is written on the `.osu` timing.

## Proof of concept

**Example chart:** [`examples/sukisuki-zecchoushou/maidata.txt`](examples/sukisuki-zecchoushou/maidata.txt), Kano - Sukisuki Zecchoushou, Master 13, DX, 449 notes (106 slides), timing from an osu! map of the song. Chart only, bring your own audio (`track.mp3`, `&first=0`). This is maigen output shared as a labelled demo.

**Numbers** (6 held-out songs the model never saw, Master):

| | maigen | real charts | [MaiGen](https://huggingface.co/Goldgom/maiChartGen) baseline* |
|---|---|---|---|
| notes on an audio onset | 85% | 88% | 74-79% |
| note count vs real | 0.99x | 1x | ~240 notes on Sukisuki (maigen: 449) |
| holds / slides / touches | 97 / 219 / 105 | 127 / 194 / 121 | almost all taps, 0-1 slides |

\*MaiGen was only measured on Sukisuki Zecchoushou (Expert / Master), not the held-out set.

Played by a human: the MaiGen baseline was "very terrible", maigen was "if the maigen name wasnt plastered on the map i would just assume a novice mapper made this".

## Model

[AfterlightHDHR/maigen](https://huggingface.co/AfterlightHDHR/maigen) on Hugging Face (`model.pt` + `new.json`), under the maigen OpenRAIL-M (see License).

## Credits

- [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) by OliBomby: base model, audio encoder, vocab and window layout.
- [MajdataPlay](https://github.com/LingFeng-bbben/MajdataPlay): simai slide rules and the player used for testing.
- [MaiGenerator / maiChartGen](https://huggingface.co/Goldgom/maiChartGen) by Goldgom: baseline and inspiration.
- maimai and its official charts belong to SEGA. This is a fan project.

## License

- **Code** (this repo): MIT, see [LICENSE](LICENSE).
- **Model weights** ([Hugging Face](https://huggingface.co/AfterlightHDHR/maigen)): [maigen OpenRAIL-M](LICENSE-WEIGHTS), based on the CreativeML Open RAIL-M. Use it freely, but generated charts may not be publicly uploaded (chart sites, public chart packs) or passed off as human-made. Clearly labelled short excerpts for research, review or demos are fine.
- **Generated charts:** if you show one, keep the "(maigen)" tag maigen puts in the title.
