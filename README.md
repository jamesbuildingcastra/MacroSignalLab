# MacroSignalLab

Desk-style macro + quant tools built with public data.

## Core Tools

### Yield Curve Monitor
Tracks:
- 2s10s and 3m10y slopes (bps)
- rolling historical percentiles
- inversion persistence and regimes

**Data:** FRED API

## Setup

```bash
pip install -r requirements.txt
export FRED_API_KEY="YOUR_KEY"
