# Deployment: the DistilBERT intent classifier as a web application, with its attention

A deployment of the fine-tuned model from [end-to-end-intent-classification-with-bert.ipynb](../workbooks/end-to-end-intent-classification-with-bert.ipynb): DistilBERT with our classification head, 59 intents of MASSIVE. It is built like the naive Bayes demo of the classical NLP session ([../../13-classical-nlp/deployment/](../../13-classical-nlp/deployment/README.md)): one back end, one web page, two containers. The page shows two things that naive Bayes does not have:

- **Who attends to whom.** In every layer, each attention head gives each token a weighted average of all tokens. The page shows these weights, the **attention**, for every layer and head: as lines between the tokens, as a table of percentages, and as 72 small tables at once.
- **Order matters.** Naive Bayes counts words, so *i don't like this song* and *song this like don't i* look the same to it. The page runs both through DistilBERT and shows the difference.

## 1. What the application is

```mermaid
flowchart LR
    B["Browser"] -- "page" --> F["frontend: nginx<br/>localhost:3003"]
    F -- "/api/predict" --> A["backend: FastAPI<br/>localhost:8002"]
    P["Other programs<br/>curl, scripts"] -- "/predict" --> A
    A --> M["backend/models/<br/>distilbert-english-massive-intents/"]
```

```text
deployment/
├── docker-compose.yml              wires the two services: build each folder, publish ports, start order
├── backend/                        service "backend": the Python project
│   ├── Dockerfile                  the recipe for the back-end container
│   ├── pyproject.toml, uv.lock     libraries pinned to one version (PyTorch CPU build, transformers, FastAPI)
│   ├── src/
│   │   └── request_intent/         the Python package
│   │       ├── config.py           settings: where the model folder is, the longest request
│   │       ├── model.py            the notebook's IntentClassifier, built without any download, and the loading code
│   │       ├── schemas.py          what a request and a response of the API look like
│   │       ├── explain.py          one request in: intent, attention weights, effect of each word, order test out
│   │       └── api.py              the FastAPI app: loads the model once, answers /health and /predict
│   └── models/                     the model folder, copied from the notebook (step 2 below; not in git)
└── frontend/                       service "frontend": the web page
    ├── Dockerfile                  the recipe for the front-end container (nginx)
    ├── nginx.conf                  serves the page, passes /api/ on to the back end
    └── index.html, style.css, app.js
```

The ports are **8002** (API) and **3003** (page), one more than the naive Bayes demo, so both can run at the same time.

There is no training command. Fine-tuning DistilBERT takes a GPU for a reasonable time, so the notebook trains the model and saves it ("Save the model" in step 7); the back end only loads the saved folder. It builds the encoder from its configuration and loads the fine-tuned weights into it, so it never downloads anything from the Hugging Face Hub, and the container starts without an internet connection.

## 2. Copy the model and start everything

You need Docker with Docker Compose ([Getting started, step 8](../../../GETTING_STARTED.md#step-8--install-docker-desktop-with-docker-compose)) and the model folder that the notebook saved.

```bash
# 1. Copy the saved model folder (about 0.27 GB) into the back end; Docker copies it into the image.
cd sessions/14-llms-and-embeddings/deployment
cp -R ../workbooks/models/distilbert-english-massive-intents backend/models/

# 2. Build both images and start both containers. The first build downloads PyTorch (CPU build) and takes a few minutes;
#    later builds reuse it. Leave this terminal open: it shows the logs.
docker compose up --build --watch
```

`--watch` copies a saved `index.html`, `style.css` or `app.js` into the running page at once; refresh the browser to see it. After a change to the back end or a new model folder, stop and run the command again.

> **Port already in use?** Another program holds 3003 or 8002. Find and remove the container as in the [naive Bayes demo](../../13-classical-nlp/deployment/README.md#2-train-the-model-and-start-everything), with the port numbers of this demo.

## 3. First, the back end on its own

1. Open **http://localhost:8002/docs**, open `POST /predict`, click **Try it out** and **Execute**.
2. The answer holds the intent and the 5 most probable intents, the tokens, `words` (the effect of each word), `reversed_order` (the order test) and `attention`: `attention[layer][head][from][to]`, 6 × 12 tables, one row per token, every row adds up to 1.
3. From a terminal:

```bash
curl -X POST http://localhost:8002/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "wake me up at seven tomorrow"}'
```

## 4. Then the page

Open **http://localhost:3003**, type a request or click one of the example pairs, and click **Predict** (or press ⌘ + Enter / Ctrl + Enter).

**Who attends to whom.** Choose a layer (1 to 6) and a head (1 to 12, or the average of the 12). The five boxes say where the attention of the words goes in that table: to [CLS] and [SEP], to itself, to the previous token, to the next token, or to all other tokens. Hover or click a token on the left of the lines view: its lines turn red, as wide as its weights, and the table on the right outlines its row. **Play the layers** steps from layer 1 to 6. The 72 small tables below show every layer and head at once; many heads follow one of the patterns that Clark et al. found in BERT ([What Does BERT Look At?](https://aclanthology.org/W19-4828/), 2019): attention parked on [SEP], or on the next or the previous token.

**How the words reach the decision.** In naive Bayes, the pushes of the words add up exactly to the decision. In BERT they cannot, because the words mix in six layers and only the [CLS] vector goes on to the head. So the back end **measures** each word: it runs the request again without the word and reports the change in the probability of the predicted intent, in percentage points. The grey bar under each word shows how much [CLS] looks at it in the last layer. The two often disagree: high attention does not mean a word decides ([Attention is not Explanation](https://aclanthology.org/N19-1357/), Jain and Wallace, 2019). Click a word to open its attention above.

**Does the order of the words matter?** The same words in reverse order, through the same model. A bag-of-words model would give exactly the same answer twice.

The model card shows two times: one forward pass (the model's time, about 10 to 30 ms on a laptop CPU), and the round trip, which also includes one extra pass for all the requests without one word and in reverse order.

## 5. Stop the application

Press `Ctrl + C` in the terminal that runs `docker compose up`, then:

```bash
docker compose down
```
