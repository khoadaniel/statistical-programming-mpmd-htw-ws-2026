# Deployment: the movie review sentiment model as a web application

A minimal deployment of the model chosen in [end-to-end-movie-review-sentiment-classification.ipynb](../workbooks/end-to-end-movie-review-sentiment-classification.ipynb): TF-IDF with single words and word pairs, multinomial naive Bayes, and the decision threshold 0.467.

## 1. What the application is

One model, two services, each in its own folder with its own Dockerfile, and each running in its own container:

- **Back end** ([backend/](backend/), API in [backend/src/movie_review_sentiment/api.py](backend/src/movie_review_sentiment/api.py)): a FastAPI web API. It loads the model file once at start-up and answers `POST /predict` with the label, the probability of *positive*, the threshold, the time the model took, and how each word and word pair of the review pushed the decision.
- **Front end** ([frontend/](frontend/)): one HTML page with CSS and JavaScript, served by nginx. You type a review, the page asks the back end and shows the result.

```mermaid
flowchart LR
    B["Browser"] -- "page" --> F["frontend: nginx<br/>localhost:3002"]
    F -- "/api/predict" --> A["backend: FastAPI<br/>localhost:8001"]
    P["Other programs<br/>curl, scripts"] -- "/predict" --> A
    A --> M["backend/models/<br/>sentiment_model.joblib"]
```

```text
deployment/
├── docker-compose.yml              wires the two services: build each folder, publish ports, start order
├── backend/                        service "backend": the Python project
│   ├── Dockerfile                  the recipe for the back-end container
│   ├── pyproject.toml, uv.lock     libraries pinned to one version, the train-model command
│   ├── src/
│   │   └── movie_review_sentiment/ the Python package
│   │       ├── config.py           settings that training and serving share: model path, threshold, data set
│   │       ├── train.py            fits the pipeline and saves it with the threshold to models/
│   │       ├── schemas.py          what a request and a response of the API look like
│   │       ├── explain.py          splits each prediction into one push per word and word pair
│   │       └── api.py              the FastAPI app: loads the model once, answers /health and /predict
│   └── models/                     the trained model file (created by train-model, not in git)
└── frontend/                       service "frontend": the web page
    ├── Dockerfile                  the recipe for the front-end container (nginx)
    ├── nginx.conf                  serves the page, passes /api/ on to the back end
    └── index.html, style.css, app.js
```

Why this layout:

- **One folder per service.** `docker-compose.yml` builds each service from its own folder (`build.context: ./backend`, `./frontend`), so each image gets only the files of its folder, and each service can be changed, built or replaced on its own.
- **The code is a package in `src/`** (the *src layout*, which `uv init --package` creates). Python imports it only after uv installs it, so the code you test is the code the container runs ([src layout vs flat layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/)).
- **Training and serving are separate modules.** The API never imports `train.py`, so the back-end image needs neither pandas nor the Hub client. Both read the model path from `config.py`, so they cannot disagree about it.
- **Code, model and settings are kept apart:** code in `src/`, the trained file in `models/`, the container recipes next to what they build. The back-end Dockerfile follows the [uv Docker guide](https://docs.astral.sh/uv/guides/integration/docker/): libraries first, then the package, so a code change does not reinstall the libraries.

## 2. Train the model and start everything

You need uv, which you installed with the course setup, and Docker with Docker Compose. If `docker compose version` does not print a version, install it as described in [Getting started, step 8](../../../GETTING_STARTED.md#step-8--install-docker-desktop-with-docker-compose).

```bash
# 1. Train once, in the backend folder: downloads the data, fits the pipeline, prints the test ROC AUC
#    (the notebook has 0.8731) and writes backend/models/sentiment_model.joblib.
#    --group train adds pandas and the Hub client for this step only.
cd sessions/13-classical-nlp/deployment/backend
uv run --group train train-model

# 2. Back in the deployment folder: build both images and start both containers.
#    --build builds the images again, so changed code and a new model file are included.
#    Leave this terminal open: it shows the logs.
cd ..
docker compose up --build --watch
```

`--watch` keeps the front end in step with your code: when you save `index.html`, `style.css` or `app.js`, Compose copies the file into the running nginx container, and a refresh of the browser shows the change; a change to `nginx.conf` restarts the container (the `develop.watch` block in `docker-compose.yml`). Without `--watch`, the containers keep the files of the last build. The back end is not watched: after a change to its code or model, stop and run the command again.

Compose starts the back end first and the front end only after the back end answers `GET /health` (the `healthcheck` in `docker-compose.yml`). The model file is built into the back-end image, so after you train again, run the command again.

> **Port already in use?** If the start stops with *port is already allocated* (or *address already in use*), another program still holds port 3002 or 8001, often a container you forgot to stop. Find it and remove it, here for port 8001:
>
> ```bash
> # a container? list the containers that publish port 8001, then remove them (-f: stop them first)
> docker ps --filter "publish=8001"
> docker rm -f $(docker ps -q --filter "publish=8001")
>
> # no container listed? a program outside Docker; stop it (macOS, Linux, WSL)
> lsof -ti tcp:8001 | xargs kill
> ```
>
> Then run `docker compose up --build` again.

## 3. First, the back end on its own

In production, other programs use a model through its **API**, not through a web page: a shop's system, a batch job, another service. So look at the back end first.

1. Open **http://localhost:8001/docs**. FastAPI wrote this page (Swagger UI) from the code: every endpoint, the schema of the request and the response, and an example.
2. Open `POST /predict`, click **Try it out**, keep or change the example text, and click **Execute**. You see the request as a `curl` command, the status code (200) and the JSON answer. Try an empty text: the answer is 422, because the schema requires at least one character.
3. Open **http://localhost:8001/openapi.json**. This is the same description as machine-readable JSON (the OpenAPI standard). Other tools read it to generate clients or tests.
4. Call the API from a second terminal:

```bash
curl http://localhost:8001/health

curl -X POST http://localhost:8001/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "the plot is a mess and the jokes fall flat ."}'
```

`-X POST` sets the method, `-H` adds a header that says the body is JSON, and `-d` is the body.

## 4. Then the front end

Open **http://localhost:3002**, type a review and click **Predict** (or press ⌘ + Enter / Ctrl + Enter). The page shows the label and the probability as a bar, with a line at the threshold. The history lists the results of this visit; refreshing the page clears it.

The page sends its requests to `/api/predict` on its own address. nginx passes them on to the back end ([frontend/nginx.conf](frontend/nginx.conf) explains why a proxy and not CORS).

Below, **How the model decided** shows why. For naive Bayes the explanation is exact: every word and word pair of the review pushes the log-odds by its TF-IDF weight times its log-likelihood ratio (the quantity of the notebook's explainability section), the pushes and the prior add up to the log-odds, and the sigmoid turns the log-odds into the probability. The flow diagram draws each push as an arrow as wide as the push; move the mouse over a term to see its words in the review. Words the model never saw in training push nothing, and the vectorizer drops punctuation and one-letter words, so *a warm , funny* gives the pair *warm funny*. The result card also shows two times: the model's time inside the back end, and the round trip that the browser measures.

The model was trained on lower-case quotes with spaces before punctuation (*a warm , funny film .*). The vectorizer lower-cases the text and ignores punctuation, so ordinary typing works too.

## 5. Stop the application

Press `Ctrl + C` in the terminal that runs `docker compose up`, then remove the containers and their network:

```bash
docker compose down
```
