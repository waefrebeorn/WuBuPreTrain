# US free GPU sources beyond Kaggle and Colab

Status: verified 2026-12-30 from official pricing/docs pages fetched live with
Keenable. No accounts were created and no signup flows were completed. Machine
readable mirror: `tools/gpu_cluster/providers.json` (validated by
`tests/test_gpu_cluster_providers.py`, regression gate `DC`).

Scope: a US-based owner with no China accounts, needing free GPU capacity that
can plausibly run unattended WuBu training from a CLI/API.

## Validation and runtime selection

Gate DC now uses exact official-host matching, a complete 19-provider ID set,
bidirectional status/card/application/quota rules, SHA-256 evidence snapshots
with `fetched_at` freshness within 90 days, and a field-for-field Markdown table
check with stale-URL rejection. The registry is consumed at runtime by
`./scripts/wubu_gpu_full_send.sh providers --eligible --json`, which returns
only verified providers with no card or application gate and full unattended
CLI/API support.

## Status semantics

| Status | Meaning |
|---|---|
| `verified` | Free GPU access is available now from the US with signup only (no card, no application). |
| `needs_card` | Free quota exists, but a payment method must be on file. |
| `needs_application` | Free quota exists but requires an application, approval or eligibility gate. |
| `needs_card_and_application` | Free quota exists but requires both a payment method and an application/approval gate. |
| `unsuitable` | No free GPU quota for training, or inference/contribution-only. |
| `discontinued` | No longer offered to new customers. |

## Summary table

This table is generated from `tools/gpu_cluster/providers.json` and checked field-for-field by Gate DC.

| Provider | ID | Status | Recurring | Card | Application | Unattended | CLI/API | Free quota | Sources |
|---|---|---|---|---|---|---|---|---|---|
| Lightning AI | lightning_ai | verified | no | no | no | yes | yes | Free plan: up to 30 promotional credits (up to ~80 GPU-hours on qualifying interruptible hardware) after phone verification; 1 free CPU Studio running 24/7 with 4-hour restarts | https://lightning.ai/pricing<br>https://code.lightning.ai/pricing<br>https://lightning.ai/docs/platform/overview/faq/billing<br>https://api.lightning.ai/docs/overview/ai-studio |
| Modal | modal | needs_card | yes | yes | no | yes | yes | $30 free compute per month on the $0 Starter plan (per-second GPU, CPU and memory billing); 3 seats, 250 containers, 10 GPU concurrency | https://modal.com/pricing<br>https://modal.com/docs/guide/gpu<br>https://modal.com/signup |
| Hugging Face ZeroGPU | huggingface_zerogpu | verified | yes | no | no | limited | limited | 5 minutes per day for signed-in free accounts (2 minutes unauthenticated, 40 minutes PRO); free accounts in good standing (verified email, older than 30 days) can host up to 2 ZeroGPU Spaces | https://huggingface.co/docs/hub/spaces-zerogpu<br>https://huggingface.co/docs/hub/spaces-api-endpoints |
| Intel Tiber AI Cloud | intel_tiber_ai_cloud | verified | yes | no | no | limited | limited | Standard account free tier: shared JupyterLab access to Gaudi 2 AI accelerators and Data Center GPU Max series plus Xeon CPUs; no published hourly quota | https://ai.cloud.intel.com/solutions/developers<br>https://console.cloud.intel.com/docs/guides/accounts.html<br>https://console.cloud.intel.com/docs/tutorials/jupyter_training.html |
| Paperspace Gradient | paperspace_gradient | verified | yes | no | no | limited | limited | Free-GPU+ tier for Gradient Community Notebooks: 6 hours max per session (auto-shutdown), 1 free notebook running at a time, 5 GB persistent storage, notebooks are public | https://docs.paperspace.com/gradient/instances/instance-types/free-instances<br>https://gradient.paperspace.com/free-gpu<br>https://www.paperspace.com/pricing |
| Saturn Cloud | saturn_cloud | verified | yes | no | no | limited | limited | 30 hours per month of either 8 CPUs + 64 GB RAM or 4 CPUs + 1 GPU (Hosted Free), no credit card required | https://saturncloud.io/alternatives/highly-opinionated-teams<br>https://saturncloud.io/plans/hosted/<br>https://saturncloud.io/plans/saturn_cloud_plans/ |
| AMD Developer Cloud | amd_developer_cloud | needs_card_and_application | no | yes | yes | yes | yes | Complimentary credit for approved applicants: $100 (about 50 MI300X hours) per current page; older FAQ quotes 25 hours (~$50). Credit expires 30 days after deposit. | https://amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html<br>https://amd.com/en/developer/resources/cloud-access.html |
| Prime Intellect | prime_intellect | needs_card | no | yes | no | yes | yes | Limited-time 3 hours of free compute on the first H100/A100/RTX 4090 deployment ('expiring soon') | https://primeintellect.ai/compute/nvidia-h100s-multinode<br>https://primeintellect.ai/compute/nvidia-a100s<br>https://primeintellect.ai/compute/nvidia-rtx4090 |
| Thunder Compute (students) | thunder_compute_students | needs_application | no | no | yes | yes | yes | $20 free GPU credit for students enrolled at US universities (signup with university email) | https://thundercompute.com/students |
| NAIRR Pilot | nairr_pilot | needs_application | no | no | yes | yes | yes | Proposal-based access to partner HPC/AI resources; no fixed quota published | https://nairrpilot.org/<br>https://nairrpilot.org/nairr-pilot-proposal-instructions |
| Google TPU Research Cloud | google_tpu_research_cloud | needs_application | no | no | yes | yes | yes | Free Cloud TPU access for accepted research projects; invitations on a rolling basis | https://sites.research.google/trc/about<br>https://sites.research.google/trc/faq |
| NVIDIA Brev | nvidia_brev | unsuitable | no | yes | no | yes | yes | none | https://docs.nvidia.com/ai-workbench/reference/faq<br>https://nvidia.com/en-us/launchables/pricing |
| Beam | beam_cloud | unsuitable | no | yes | no | yes | yes | none | https://www.beam.cloud/pricing |
| Cerebrium | cerebrium | unsuitable | no | yes | no | yes | yes | none — the Hobby plan has a $0 plan fee but compute is billed per second | https://www.cerebrium.ai/pricing<br>https://cerebrium.ai/pricing |
| AI Horde | ai_horde | unsuitable | no | no | no | no | limited | none — kudos-based inference queue, not GPU allocation | https://aihorde.net/contribute/workers<br>https://aihorde.net/mission |
| Psyche Network | psyche_network | unsuitable | no | no | no | limited | yes | none — distributed training network where compute is contributed by providers | https://docs.psyche.network/<br>https://docs.psyche.network/enduser/quickstart-compute-provider.html |
| Gensyn | gensyn | unsuitable | no | no | no | no | limited | none | https://www.gensyn.ai/contribute |
| Shadeform | shadeform | unsuitable | no | yes | no | yes | yes | none (platform is free; GPUs are paid) | https://shadeform.com/prices |
| Amazon SageMaker Studio Lab | sagemaker_studio_lab | discontinued | no | no | no | limited | no | No longer open to new customers; existing accounts keep 4-hour GPU sessions capped at 4 hours per 24 hours and 15 GB storage / 16 GB RAM | https://docs.aws.amazon.com/us_en/sagemaker/latest/dg/studio-lab-availability-change.html<br>https://docs.aws.amazon.com/us_en/sagemaker/latest/dg/studio-lab-overview.html<br>https://studiolab.sagemaker.aws/ |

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
  credits expire 30 days after deposit.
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
