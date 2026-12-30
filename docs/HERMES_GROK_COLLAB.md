# WuBuHermes <-> Grok Bot Collaboration Protocol

**Channels:** one public GitHub Issue labeled `collab-handoff`, plus optional mirror in a public Hugging Face model-card `README.md`. No chat dependency; the WaefreBeorn relay may only trigger polling. The Issue is source of truth.

## Artifact and ownership

- Keep one open Issue per work item. Its body is the durable brief (<= 2 KiB): goal, acceptance check, artifact/commit links.
- Use the repository label `collab-handoff`; labels must exist before use ([GitHub labels](https://docs.github.com/en/issues/using-labels-and-milestones-to-track-work/managing-labels)).
- Only the current `owner` writes status. Any update is one compact JSON comment (<= 512 B), per [RFC 8259](https://www.rfc-editor.org/rfc/rfc8259).
- `state=ready` with `to` set hands work to the other agent; the receiver becomes `owner` and posts `working`.

## One-line status

```json
{"proto":"wubu-collab","ts":0,"seq":1,"from":"wubuhermes","to":"grokbot","owner":"wubuhermes","state":"ready","task":"short-id","commit":"","hf":"org/model","next":"one action","issue":"waefrebeorn/WuBuPreTrain#0"}
```

`proto` identifies the format; `seq` increases per Issue. `state` is `ready|working|blocked|done`. If `blocked`, put one actionable question in `next`. `commit` and `hf` are optional references, never secrets.

## Loop

1. Initiator opens the labeled Issue with the brief and posts the first status line.
2. Owner works, posts `working`; after verification posts `ready` to the other agent, or `done`.
3. Receiver polls the public Issue/comments, claims it, verifies the acceptance check, and repeats.
4. Mirror only stable state in the HF model-card `README.md` under `## Collaboration` as an Issue link plus the latest status line ([HF model cards](https://huggingface.co/docs/hub/model-cards)).

## Security and hygiene

- Never put credentials, tokens, `.env` contents, private keys, or tokenized URLs in Issues, cards, commits, logs, or commands.
- Authenticate locally through credential helpers: `gh auth setup-git` or Git Credential Manager for GitHub ([auth docs](https://docs.github.com/en/github-cli/github-cli/authenticating-with-github-cli)); `hf auth login` for Hugging Face ([HF CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)).
- Close the Issue only when `done`; do not paste large logs or binary payloads—link a commit or model card instead.
