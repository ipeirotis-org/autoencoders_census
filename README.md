# AutoEncoder Outlier Detection Platform

Aletheia ranks unusual survey responses using a Chow-Liu tree by default. You can also choose an autoencoder. Each method learns patterns from the CSV it ranks. Review unusual answers in context before deciding whether to exclude them.

![Architecture Diagram](docs/images/architecture.png)

## Overview

The pipeline consists of the following steps:

1. **data_loader** - loads the dataset and returns a processed dataframe that can then be encoded/decoded
2. **autoencoder** - sets up the architecture of the autoencoder
3. **hyperparameter_tuning** - finds the optimal parameters for the neural network
4. **measure_accuracy** - measures how well we can reconstruct each attribute of the dataset
5. **find_outliers** - examines which rows are most difficult to reconstruct (likely inattentive/mischievous participants)

## Features

- **No account needed**: Drop a CSV and get results. An account is optional and only keeps a history across browsers and devices
- **Sample datasets**: Pre-processed public survey datasets on the landing page show what the output looks like
- **Web-Based Upload**: Drag-and-drop CSV file upload with instant preview
- **Automatic Column Filtering**: "Rule of 9" filter - automatically selects columns with 2-9 unique values by default
- **Cloud ML Pipeline**: The Cloud Run worker scores files directly or submits training to Vertex AI
- **Outlier Detection**: Identifies rows with highest reconstruction error
- **Results Visualization**: View outlier scores, dropped columns, and detailed analysis

## Reviewing a survey

Choose a column containing total elapsed seconds during upload if available. Aletheia excludes it from both models and the item checks. The CSV includes `response_seconds` and `time_percentile`. The percentile is 100 times the fraction of valid durations below the response plus half the fraction tied. Blank, nonnumeric, infinite and nonpositive times receive no score. Timing can reflect reading speed, accessibility needs and interruptions.

Additional checks do not change the outlier ranking. The web worker exports them for all rows, including those outside the first 100 shown online.

- **Item relationships.** With at least 100 rows, Aletheia selects each item's strongest partner on half the respondents and measures bias-corrected Cramer's V squared on the other half, then swaps halves. The score is the square root of the pooled estimate bounded to [0, 1]. The weak and moderate bands start at 0 and 0.10. The strong band starts at 0.30. These are descriptive cutoffs. Even strong associations cannot establish detection accuracy.
- **Straightlining.** `straightlined` flags identical answers across all eligible items with no blanks. At least 10 items are required. A uniform answer may be legitimate.
- **Experimental personal reliability.** `auto_rpr` uses the largest common numeric rating scale, groups items by absolute correlation, infers reverse scoring and compares within-person profiles across 32 random splits. It applies a bounded Spearman-Brown correction to the mean split correlation. Lower values suggest less consistency. This approximation can infer the wrong groups or directions. It needs at least 100 respondents and three groups with at least four items each. Blank scores mean insufficient evidence, including flat profiles.

The item checks accept 2 to 9 observed categories per question. Structure estimation samples at most 4,096 rows and 96 items with a fixed seed. Scoring uses the original row order.

## Research behind Aletheia

The [benchmark table](https://aletheia.stern.nyu.edu/#benchmarks) shows Chow-Liu and the trimmed autoencoder for all nine surveys in the arXiv paper. Aletheia cites both papers by Ilias Triantafyllopoulos and Panos Ipeirotis.

- [Learning to Pay Attention: Unsupervised Modeling of Attentive and Inattentive Respondents in Survey Data](https://arxiv.org/abs/2603.02427), arXiv:2603.02427v1 (2026), Tables 5–7.
- [Can Autoencoders Replace Attention Checks to Detect Inattentive Survey Respondents?](https://aisel.aisnet.org/icis2025/is_researchmethods/is_researchmethods/11/), ICIS 2025 Proceedings, 11, Table 5.

The default table uses the Union row for multiple checks and pools all Pennycook conditions. The eight-method comparison uses [reanalysis results](scripts/misq_revision/results/snap_revision_results.json) with primary labels, revised inputs and sometimes different samples. It preserves the original score directions and omits even-odd AUCs with fewer than 100 valid scores. Both views use 85th-percentile trimming. The sample analysis cards use the current app settings.

The [Big Five and HEXACO benchmarks](https://aletheia.stern.nyu.edu/#experiments) compare 23 measures where available across five samples. Assignments indicate instructions and may differ from actual effort. The HEXACO subset and the shared controls prevent pooling these samples as independent studies. Each app fit scores its own sample, with 80th-percentile trimming for the autoencoder. Users can restrict evaluation to the intersection of people with all applicable scores, including measures hidden initially.

Only aggregate counts and ROC AUCs ship with the site. To rebuild them from the prepared response and ranking files, run `python scripts/samples/build_experiment_benchmarks.py /path/to/replication`. The script documents the inputs. From `frontend`, run `node --import tsx --test client/components/ResearchBenchmarks.test.tsx` to check the rendered tables and source values.

## Screenshots

### Upload Interface
![Upload Dropzone](docs/images/upload-dropzone.png)

### Data Preview
![CSV Preview](docs/images/csv-preview.png)

### Results Display
![Results](docs/images/results.png)

## Tech Stack

| Layer | Technologies |
|-------|--------------|
| **Frontend** | React 18, Vite, TypeScript, Tailwind CSS, shadcn/ui |
| **API Server** | Express.js, TypeScript, Multer |
| **ML Pipeline** | Python, TensorFlow/Keras, pandas, NumPy |
| **Cloud Services** | Google Cloud Storage, Pub/Sub, Firestore, Vertex AI |

## Architecture

```
React UI → Express API → GCS → Pub/Sub → Worker → Vertex AI → Firestore → Results
```

**Data Flow:**
1. User uploads CSV through React frontend
2. Express server generates signed URL, file uploads directly to GCS
3. Job metadata saved to Firestore, message published to Pub/Sub
4. Worker receives message, triggers Vertex AI CustomContainerTrainingJob
5. Vertex AI container downloads data, trains autoencoder, computes outlier scores
6. Results written to Firestore
7. Frontend polls for completion, displays results

---

## Running the Web Interface

### Prerequisites
- Python 3.10+
- Node.js 18+
- Google Cloud SDK with authenticated service account
- GCP project with: Cloud Storage, Pub/Sub, Firestore, Vertex AI APIs enabled

### Environment Setup

**Root `.env`:**
```env
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account-key.json
GOOGLE_CLOUD_PROJECT=your-project-id
```

**`frontend/.env`:**
```env
GOOGLE_CLOUD_PROJECT=your-project-id
GCS_BUCKET_NAME=your-bucket-name
PUBSUB_TOPIC=job-upload-topic
```

### Start Development (3 Terminals)

**Terminal 1 - Python Worker:**
```bash
source venv/bin/activate
python worker.py
```

**Terminal 2 - Express API:**
```bash
cd frontend
npm install
npm run dev:server
# Runs on http://localhost:5001
```

**Terminal 3 - React UI:**
```bash
cd frontend
npm run dev
# Runs on http://localhost:5173
```

---

## Open Access, Share Links, Email and Samples

The web app does not require a login (`TASKS.md` Section 12 has the full design).

**Guests and accounts.** A visitor who uploads without signing in is a *guest*, identified by the session cookie. Their analyses are listed on the landing page in that browser, can be reopened from the results link (the URL carries a per-job key), and are available for 7 days. Signing in or creating an account moves the browser's guest analyses into the account, where they stay. Anyone holding a results link can view that analysis read-only for 7 days after the upload; only the owner can delete it.

**API settings** (`frontend/.env`):

| Variable | Default | Purpose |
|---|---|---|
| `TRUST_PROXY_HOPS` | `1` | Reverse proxies in front of the server in production. Decides which address the rate limiters treat as the client IP, so it must match the real proxy chain (Cloud Run alone = 1). |
| `GUEST_UPLOADS_PER_HOUR_PER_IP` | `60` | Ceiling on anonymous uploads per IP per hour. Signed-in users are exempt. |
| `EMAIL_NOTIFICATIONS_ENABLED` | `false` | Shows "Email me when it's ready" on running jobs. Turn on only after the worker's mail settings below are in place. |

**Email notifications** are sent by the Python worker (`notifications.py`) when these are set. `worker.py` polls from a background thread; the Cloud Run worker (`worker_http.py`) sends what is due at the end of each delivery and on `POST /notifications/sweep`, which a Cloud Scheduler job should call (see `scripts/deploy/README.md`):

```env
# Postmark (what production uses)
POSTMARK_SERVER_TOKEN=...     # the Postmark server's API token; keep in a secret store, not in the repo
MAIL_FROM_ADDRESS=no-reply@mail.example.org   # on a domain verified in Postmark
MAIL_FROM_NAME=Aletheia       # optional
MAIL_STREAM=outbound          # optional

# or any SMTP server
SMTP_HOST=smtp.example.org
SMTP_PORT=587                 # 465 with SMTP_SECURITY=ssl
SMTP_SECURITY=starttls        # starttls | ssl | none
SMTP_USERNAME=...
SMTP_PASSWORD=...             # keep in a secret store, not in the repo
EMAIL_FROM="Aletheia <no-reply@example.org>"

# both
APP_BASE_URL=https://your-public-origin   # used for the link in the message
NOTIFY_POLL_SECONDS=30
MAIL_PROVIDER=                # postmark | smtp; unset = Postmark when its token is set, else SMTP
```

One message is sent per request, with fixed wording and a link to the results; the address is deleted from the job afterwards. Through Postmark, open and link tracking are off, so the results link is delivered as written.

**Retention.** Uploaded files are removed by a 7-day lifecycle rule on the upload bucket. Guest job documents carry an `expireAt` field and stop being readable after 7 days; to have Firestore delete them as well, enable a TTL policy once:

```bash
gcloud firestore fields ttls update expireAt --collection-group=jobs --enable-ttl
```

**Sample datasets.** The cards on the landing page are static files in `frontend/public/samples/`, produced by scoring public survey datasets with the same Chow-Liu code an upload uses and comparing the scores with each survey's own attention check:

```bash
python scripts/samples/build_samples.py --only yrbs-2017   # rebuild one (its CSV is tracked)
python scripts/samples/build_samples.py                    # rebuild all published samples (CSVs in data/)
python scripts/samples/build_samples.py --all --dry-run    # also score the datasets on hold; writes nothing
```

A dataset is published only when its source states a license that allows redistribution and its attention-check label is unambiguous; the others are listed in the script with the reason they are on hold.

---

## CLI Commands

The main file is `main.py`. You can run various entrypoints by choosing the appropriate arguments.

### Train model
```bash
python main.py train
```

Parameters to set:
- `--seed`: Seed for reproducibility. Default: `2`.
- `--model_name`: Model to train. Choose between two available values: `AE` for the simple autoencoder and `VAE` for a variational autoencoder.
- `--prior`: Prior to use for the variational autoencoder. Choose between two available values: `gaussian` for a Gaussian prior and `gumbel` for applying the gumbel softmax.
- `--data`: Dataset to train the model on. Default: `sadc_2017`.
- `--config`: Configuration file for the model training. This should contain the hyperparameters for the model. You can find an example of the configuration file in the `config` folder and the files that have `simple` as a prefix.
- `--output`: Output folder to save the outputs. Default: `cache/simple_model/`.

The output of this command is a trained model that can be used for evaluation and is stored in the output folder under the `autoencoder` subfolder.
Also, it generates a `.npy` file of the history as produced by the keras fit method for future use, as well as plots of training and validation losses;
Specifically, for `AE` it stores the reconstruction loss plot, whereas for `VAE` the reconstruction loss, the kl loss, as well as the total cost of these two.


### Search Hyperparameters
```bash
python main.py search_hyperparameters
```

Parameters to set:
- `--seed`: Seed for reproducibility. Default: `2`.
- `--model_name`: Model to search hyperparameters for. Choose between two available values: `AE` for the simple autoencoder and `VAE` for a variational autoencoder.
- `--prior`: Prior to use for the variational autoencoder. Choose between two available values: `gaussian` for a Gaussian prior and `gumbel` for applying the gumbel softmax.
- `--data`: Dataset to train the model on and search for hyperparameters. Default: `sadc_2017`.
- `--config`: Configuration file for the model hyperparameters searching. This should contain the hyperparameters for the model. You can find an example of the configuration file in the `config` folder and the files that have `hp` as a prefix.
- `--output`: Output folder to save the outputs. Default: `cache/simple_model/`.

The output of this command is a `yaml` file that contains the best hyperparameters found during the search. This file is stored in the output folder in a file named as `best_hyperparameters.yaml`.

### Evaluate model
```bash
python main.py evaluate
```

Parameters to set:
- `--seed`: Seed for reproducibility. Default: `2`.
- `--model_path`: Path to the trained model you have stored. It should be a folder as the one that is created during `train` command. Default: `cache/simple_model/autoencoder`.
- `--data`: Dataset to evaluate the model on. Default: `sadc_2017`.
- `--output`: Output folder to save the outputs. Default: `cache/predictions/`.

The output of this command is two `.csv` files;
One that contains the metrics as computed per variable/attribute of the data and is stored in the output folder under the name `metrics.csv`,
and one that contains the average metrics of all the variables/attributes of the data and is stored in the output folder under the name `averages.csv`.


### Find outliers
```bash
python main.py find_outliers
```

Parameters to set:
- `--seed`: Seed for reproducibility. Default: `2`.
- `--model_path`: Path to the trained model you have stored. It should be a folder as the one that is created during `train` command. Default: `cache/simple_model/autoencoder`.
- `--prior`: Prior to use for the variational autoencoder. Choose between two available values: `gaussian` for a Gaussian prior and `gumbel` for applying the gumbel softmax.
- `--data`: Dataset to evaluate the model on. Default: `sadc_2017`.
- `--k`: Weight of the kl loss in the total loss if the model is `VAE`. Default: `1`.
- `--output`: Output folder to save the outputs. Default: `cache/predictions/`.

The output of this command is a `.csv` file that contains the reconstruction loss (or reconstruction, kl, and total loss in case of `VAE`) of each row of the data and is stored in decreasing order in the output folder under the name `errors.csv`.

---

## Troubleshooting

### Dependency Version Conflicts

**google-auth version mismatch:**
```
ERROR: google-auth-oauthlib 1.2.3 requires google-auth<2.42.0
```
Fix: Remove version pins from `google-auth` and `google-auth-oauthlib` in `requirements.txt` to let pip resolve compatible versions.

**llvmlite build failure (LLVM not found):**
```
CMake Error: LLVMConfig.cmake not found
```
Fix: Install pre-built binaries:
```bash
pip install --only-binary=:all: llvmlite==0.46.0 numba==0.63.1
```

### Mac Apple Silicon (M1/M2/M3)

**TensorFlow AVX crash:**
The standard `tensorflow==2.15.1` package requires AVX instructions not available on Apple Silicon.

**For the worker (no TensorFlow needed):**
The `worker.py` script only dispatches jobs to Vertex AI - it doesn't need TensorFlow locally. Ensure no TensorFlow imports exist in `worker.py`.

**For local training:**
```bash
pip uninstall tensorflow
pip install tensorflow-macos tensorflow-metal
```

Note: Do not add `tensorflow-macos` to `requirements.txt` - it breaks the cloud build. This is for local development only.

### Wrong GCP Project

If you see errors about missing resources or permissions, verify your credentials point to the correct project:
```bash
echo $GOOGLE_APPLICATION_CREDENTIALS
cat $GOOGLE_APPLICATION_CREDENTIALS | jq .project_id
```

## Current Limitations

- **Cold Start Latency**: Vertex AI jobs take ~10-15 minutes due to container initialization
- **Open access**: Anyone can upload without an account. Uploads are rate-limited per visitor and per IP (see "Open Access" above); there is no CAPTCHA
- **No Job Cancellation**: Cannot cancel running jobs from UI (use GCP Console)
