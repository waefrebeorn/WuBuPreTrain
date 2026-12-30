# US free GPU sources beyond Kaggle and Colab

Status: verified 2026-12-30 from official pricing/docs pages fetched live with
Keenable. No accounts were created and no signup flows were completed. Machine
readable mirror: `tools/gpu_cluster/providers.json` (validated by
`tests/test_gpu_cluster_providers.py`, regression gate `DB`).

Scope: a US-based owner with no China accounts, needing free GPU capacity that
can plausibly run unattended WuBu training from a CLI/API.

## Status semantics

| Status | Meaning |
|---|---|
| `verified` | Free GPU access is available now from the US with signup only (no card, no application). |
| `needs_card` | Free quota exists, but a payment method must be on file. |
| `needs_application` | Free quota exists but requires an application, approval or eligibility gate. |
| `unsuitable` | No free GPU quota for training, or inference/contribution-only. |
| `discontinued` | No longer offered to new customers. |

## Summary table

| Provider | Status | GPU / VRAM | Free quota | Recurs | Card | Application | Unattended training | CLI/API | Source |
|---|---|---|---|---|---|---|---|---|---|
| Lightning AI | verified | T4 16GB … H200 141GB | Up to 30 promotional credits (~80 GPU-h); 1 free CPU Studio | no | no (phone verify) | no | yes ("Unlimited background execution") | yes | https://lightning.ai/pricing |
| Modal | needs_card | T4 16GB … B300 288GB | $30 compute/month on $0 Starter plan | yes | yes | no | yes (serverless functions/crons) | yes | https://modal.com/pricing |
| Hugging Face ZeroGPU | verified | RTX Pro 6000 Blackwell 48/96GB | 5 min/day (free acct); host up to 2 Spaces | yes | no | no (acct >30 days to host) | limited (Gradio call, 60 s default) | limited | https://huggingface.co/docs/hub/spaces-zerogpu |
| Intel Tiber AI Cloud | verified | Gaudi 2 / Data Center GPU Max (shared) | Shared JupyterLab free tier | yes | no | no | limited (shared interactive) | limited | https://ai.cloud.intel.com/solutions/developers |
| Paperspace Gradient | verified | Quadro M4000 8GB | Free-GPU+ notebook, 6 h/session, 1 at a time, public | yes | no | no | limited (6 h auto-shutdown) | limited | https://docs.paperspace.com/gradient/instances/instance-types/free-instances |
| Saturn Cloud | verified | single GPU (free-plan option, VRAM unspecified) | 30 h/month (8 CPU+64GB or 4 CPU+1 GPU) | yes | no | no | limited | limited | https://saturncloud.io/alternatives/highly-opinionated-teams |
| AMD Developer Cloud | needs_application | Instinct MI300X 192GB | $100 credit (~50 h); expires 10 days | no | yes | yes | yes | yes | https://amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html |
| Prime Intellect | needs_card | H100 80GB / A100 / RTX 4090 | Limited-time 3 h trial | no | yes | no | yes | yes | https://primeintellect.ai/compute/nvidia-h100s-multinode |
| Thunder Compute (students) | needs_application | RTX A6000 48GB | $20 credit for US university students | no | no | yes (student email) | yes | yes | https://thundercompute.com/students |
| NAIRR Pilot | needs_application | varies (NSF/DOE/industry GPUs) | proposal-based, no fixed quota | no | no | yes (≤3-page proposal) | yes | yes | https://nairrpilot.org/ |
| Google TPU Research Cloud | needs_application | Cloud TPU (not GPU) | free TPUs for accepted research | no | no | yes | yes | yes | https://sites.research.google/trc/about |
| NVIDIA Brev | unsuitable | L4/T4/A100/H100 via partner clouds | none | no | yes | no | yes | yes | https://docs.nvidia.com/ai-workbench/reference/faq |
| Beam | unsuitable | RTX 4090 … B300 | none | no | yes | no | yes | yes | https://www.beam.cloud/pricing |
| Cerebrium | unsuitable | T4 … B200 | none (Hobby has $0 plan fee, compute billed) | no | yes | no | yes | yes | https://www.cerebrium.ai/pricing |
| AI Horde | unsuitable | volunteer GPUs | inference kudos, not GPU allocation | no | no | no | no | limited | https://aihorde.net/contribute/workers |
| Psyche Network | unsuitable | participant-supplied GPUs | none (you contribute) | no | no | no | limited | yes | https://docs.psyche.network/ |
| Gensyn | unsuitable | participant-supplied GPUs | none (you contribute) | no | no | no | no | limited | https://www.gensyn.ai/contribute |
| Shadeform | unsuitable | partner-cloud GPUs | none (platform free, GPUs paid) | no | yes | no | yes | yes | https://shadeform.com/prices |
| SageMaker Studio Lab | discontinued | T4 16GB | closed to new customers (existing: 4 h GPU / 24 h) | no | no | no | limited | no | https://docs.aws.amazon.com/us_en/sagemaker/latest/dg/studio-lab-availability-change.html |

## Notes per provider

### Verified

- **Lightning AI** — Free plan lists "up to 30 credits" and "up to 80 free GPU
  hours to start", with 1 free CPU Studio (24/7, restarts every 4 h). Phone
  verification is required for the free GPU hours; no credit card. Billing docs
  say free credits are promotional and may change or expire. Pricing lists
  "Unlimited background execution", SSH and local IDE access.
  Sources: https://lightning.ai/pricing ,
  https://code.lightning.ai/pricing ,
  https://lightning.ai/docs/platform/overview/faq/billing ,
  https://api.lightning.ai/docs/overview/ai-studio
- **Hugging Face ZeroGPU** — Docs: free accounts get 5 min/day of shared RTX
  Pro 6000 Blackwell GPU quota (2 min unauthenticated, 40 min PRO); accounts
  older than 30 days with verified email can host up to 2 ZeroGPU Spaces.
  Gradio-only, decorated with `@spaces.GPU`, default 60 s per call. Not a
  general SSH training server.
  Sources: https://huggingface.co/docs/hub/spaces-zerogpu ,
  https://huggingface.co/docs/hub/spaces-api-endpoints
- **Intel Tiber AI Cloud** — Developer page: "Get access to shared GPUs and AI
  processors for free for your experiments." Standard accounts consume
  free-tier products only; adding a payment method upgrades to Premium. Free
  hardware is shared Gaudi 2 / Data Center GPU Max through JupyterLab for
  learning, not dedicated unattended jobs.
  Sources: https://ai.cloud.intel.com/solutions/developers ,
  https://console.cloud.intel.com/docs/guides/accounts.html ,
  https://console.cloud.intel.com/docs/tutorials/jupyter_training.html
- **Paperspace Gradient** — Free-GPU+ instance is an NVIDIA M4000 (8 GB);
  notebooks auto-shutdown after 6 h, one free notebook at a time, 5 GB
  persistent storage, notebooks are public and cannot be private.
  Sources: https://docs.paperspace.com/gradient/instances/instance-types/free-instances ,
  https://gradient.paperspace.com/free-gpu ,
  https://www.paperspace.com/pricing
- **Saturn Cloud** — Official comparison pages state 30 hours/month of either
  8 CPUs + 64 GB RAM or 4 CPUs + 1 GPU, "for as many months as users want",
  no credit card. The current pricing page now focuses on paid dedicated
  inference endpoints, so treat the free tier as legacy self-service capacity.
  Sources: https://saturncloud.io/alternatives/highly-opinionated-teams ,
  https://saturncloud.io/plans/hosted/ ,
  https://saturncloud.io/plans/saturn_cloud_plans/

### Requires a card or application

- **Modal** — Starter is $0/month with $30/month free compute credits (3 seats,
  250 containers, 10 GPU concurrency), but the GPU guide states: "Using a GPU
  requires having a valid payment method on file." Best CLI/SDK fit for
  unattended training if a card is available.
  Sources: https://modal.com/pricing ,
  https://modal.com/docs/guide/gpu , https://modal.com/signup
- **AMD Developer Cloud** — MI300X (192 GB per GPU, 8-GPU configs). Current
  page quotes $100 in AMD Developer Cloud credits for AMD AI Developer Program
  members (~50 h); older FAQ quotes an initial 25 hours (~$50). Requires an
  application ("Request Credit"), a valid credit card at account creation, and
  credits expire 10 days after deposit.
  Sources: https://amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html ,
  https://amd.com/en/developer/resources/cloud-access.html
- **Prime Intellect** — Limited-time 3 h free trial on first H100/A100/RTX 4090
  deployment; pods are deleted when credits run out and top-ups need billing.
  Sources: https://primeintellect.ai/compute/nvidia-h100s-multinode ,
  https://primeintellect.ai/compute/nvidia-a100s ,
  https://primeintellect.ai/compute/nvidia-rtx4090
- **Thunder Compute (students)** — $20 free credit for students enrolled at US
  universities; sign up with a university email.
  Source: https://thundercompute.com/students
- **NAIRR Pilot** — US national research resource: application with a ≤3-page
  proposal, NSF ACCESS accounts, partner GPU/HPC resources with no fixed quota.
  Sources: https://nairrpilot.org/ ,
  https://nairrpilot.org/nairr-pilot-proposal-instructions
- **Google TPU Research Cloud** — Free Cloud TPUs for accepted research
  applicants (rolling). TPU, not GPU.
  Sources: https://sites.research.google/trc/about ,
  https://sites.research.google/trc/faq

### Unsuitable / discontinued

- **NVIDIA Brev** — official FAQ: not free, credit card required.
  Sources: https://docs.nvidia.com/ai-workbench/reference/faq ,
  https://nvidia.com/en-us/launchables/pricing
- **Beam** — no free tier on pricing; per-second GPU tasks.
  Source: https://www.beam.cloud/pricing
- **Cerebrium** — Hobby plan is $0 plan fee but compute is always billed.
  Sources: https://www.cerebrium.ai/pricing , https://cerebrium.ai/pricing
- **AI Horde** — crowdsourced inference only; workers contribute GPUs.
  Sources: https://aihorde.net/contribute/workers , https://aihorde.net/mission
- **Psyche Network** — distributed training network where participants supply
  the compute; not a source of free GPUs.
  Sources: https://docs.psyche.network/ ,
  https://docs.psyche.network/enduser/quickstart-compute-provider.html
- **Gensyn** — RL Swarm runs on participant hardware; you contribute compute.
  Source: https://www.gensyn.ai/contribute
- **Shadeform** — platform is free, GPUs are paid at provider rates.
  Source: https://shadeform.com/prices
- **Amazon SageMaker Studio Lab** — AWS: "no longer open to new customers";
  existing accounts keep 4 h GPU sessions capped at 4 h per 24 h.
  Sources: https://docs.aws.amazon.com/us_en/sagemaker/latest/dg/studio-lab-availability-change.html ,
  https://docs.aws.amazon.com/us_en/sagemaker/latest/dg/studio-lab-overview.html ,
  https://studiolab.sagemaker.aws/

## Ranked shortlist (US owner, free, unattended training preferred)

1. **Modal** — $30/month recurring credits, full CLI/SDK, unattended
   serverless jobs; requires a card on file. https://modal.com/pricing
2. **Lightning AI** — ~80 GPU-hours of promotional credits + free CPU Studio,
   no card (phone verification), unlimited background execution.
   https://lightning.ai/pricing
3. **Saturn Cloud** — 30 h/month free GPU allowance, no card; legacy
   self-service. https://saturncloud.io/alternatives/highly-opinionated-teams
4. **Paperspace Gradient** — free M4000 8 GB notebooks, 6 h sessions, no card.
   https://docs.paperspace.com/gradient/instances/instance-types/free-instances
5. **Intel Tiber AI Cloud** — free shared Gaudi 2 / GPU Max JupyterLab, no card.
   https://ai.cloud.intel.com/solutions/developers
6. **AMD Developer Cloud** — MI300X 192 GB with $100 credits; application + card.
   https://amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html
7. **Prime Intellect** — 3 h free H100 trial; card required.
   https://primeintellect.ai/compute/nvidia-h100s-multinode
8. **Academic gates** — NAIRR Pilot (https://nairrpilot.org/), Google TPU
   Research Cloud (https://sites.research.google/trc/about), Thunder Compute
   students (https://thundercompute.com/students).
9. **Demos / inference only** — Hugging Face ZeroGPU
   (https://huggingface.co/docs/hub/spaces-zerogpu).

Not usable for free unattended GPU training: NVIDIA Brev, Beam, Cerebrium,
AI Horde, Psyche, Gensyn, Shadeform; SageMaker Studio Lab is closed to new
customers.
