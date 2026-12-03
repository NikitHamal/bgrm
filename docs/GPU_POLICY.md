# GPU-box usage policy (hard rules)

A previous session got the account's GPU quota restricted after tunnels/APIs were exposed from the GPU box. Rules since then:

* **No inbound services from the GPU box**: no Cloudflare/ngrok/any tunnel, no HTTP/API servers, no port forwarding, no demo hosting.
  Inference demos run in the *visitor's* browser (ONNX Runtime Web, GitHub Pages); nothing is ever served from the GPU.
* The GPU box only runs: the trainer processes (`nepmatte.train`), the orchestrator, and four tiny outbound-only helpers
  (live status collector, checkpoint shipper -> GitHub Releases, site publisher -> `gh-pages`, MoLab cards).
* Outbound traffic is limited to dataset/weights download at staging and low-frequency uploads (releases every 60 min, site every 15 min).
* GPU is kept busy only by training (no idle-keepalive hacks, no crypto-like loops, no unrelated jobs).
* Credentials live only in `/tmp` on the box (never in git, logs, or commits).
