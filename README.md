# mini-predict-ai

An early prototype combining a small C++20 Pre-LN Transformer engine with a zero-dependency Python web server, live Wikipedia context fetching, top-5 next-character probability forecasting, and perplexity scoring.

This is just a starting version meant for learning and experimenting, so outputs can still look rough or noisy depending on the text and settings.

## How to Run

You need to run the server in your terminal first and keep that terminal window open while using the page. If you stop the terminal, the browser page will stop responding.

On Windows PowerShell:

```powershell
\(env:Path = "C:\msys64\ucrt64\bin;\)env:Path"; python server.py
```

While the server is still running, open `http://127.0.0.1:8080` in your browser.

## Screenshots

<figure align="center">
  <img src="assets/wiki-search.png" alt="Fetching Saudi Arabia from Wikipedia into the training corpus" width="700">
  <figcaption>General search for Saudi Arabia fetched from Wikipedia into the active training corpus.</figcaption>
</figure>

<figure align="center">
  <img src="assets/predict-panel.png" alt="Prompt box, Temperature and Epochs sliders, and Predict & Generate button" width="700">
  <figcaption>The prompt input box with the Predict & Generate button that runs the prediction.</figcaption>
</figure>

## Controls You See When Opening the Page

- 1. Pull live topic from Wikipedia into the model's training corpus: Type any topic (for example `Saudi Arabia`) and click Fetch Web to load text into the corpus box below.
- 2. Active knowledge corpus (any domain text): Shows the loaded Wikipedia text or any custom text you paste for training.
- 3. Prompt to predict & continue:
  - Prompt input: Starting words the model continues from (for example `saudi arabia`).
  - Temperature (shown at `0.45`): Controls how predictable or random the next character choice is. Lower values (`0.1` to `0.3`) pick safer characters and can repeat text, middle values (`0.4` to `0.8`) balance readability and variety, and higher values (`1.0+`) add randomness.
  - Epochs (shown at `110`): How many full passes the engine makes over the training text before generating output. Low values (`20` to `60`) finish fast but stay messy, medium values (`150` to `350`) work well for short tests, and very high values (`600+`) can copy the training text too closely.
  - Predict & Generate button: Starts training on the active corpus and generates the continuation below.
- 4. Top-5 next-character probability forecast: Lists the five most likely next characters and their probabilities alongside the output box at the bottom.

## Sample C++20 Engine Output (`--json`)

```json
{"first_loss":3.3968,"final_loss":0.0449,"vocab_size":27,"surprisal":0.2554,"perplexity":1.2910,"completion":"orbital mechanics predicthwerede co","top_next":[{"token":"m","prob":1.0000},{"token":"e","prob":0.0000},{"token":"q","prob":0.0000},{"token":"c","prob":0.0000},{"token":"d","prob":0.0000}]}
```
