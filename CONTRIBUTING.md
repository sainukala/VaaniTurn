# Contributing to VaaniTurn

Thank you for helping make voice agents work for Indian callers.

**Most wanted**
- **Scenarios** in `scenarios/` (one YAML file each; see the existing ten and the format in the README).
  Real customer-service situations with phone numbers, pincodes, amounts and names are the most useful.
- **Consented recordings**: real Hinglish callers reading scenario lines over real phone lines, with written
  consent to publish. These calibrate the phone-line presets and keep the synthetic caller honest.
- **Real background noise** recorded in India (traffic, markets, TV, fans), with permission to share.
- **Connectors** for more ways agents take calls (SIP, Exotel, Plivo, Vonage).
- **Other languages**: launch scope is Hindi-English; Tamil, Telugu, Bengali, Marathi and others are welcome.

**Before a pull request**: run `pytest`, and run `vaaniturn scenarios` if you touched scenarios.

**Benchmark results** for a vendor's agent: share the set-up you used (ideally `agents/AGENT_INSTRUCTIONS.md`)
and the `report.json`. We share results with the vendor before they appear on the leaderboard.

Please be kind in issues and reviews. Vendors are welcome here: the goal is better agents, not dunking.
