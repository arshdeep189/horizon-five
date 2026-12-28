# Decision log

## 001 · Forecast quality

Use log loss to select models because the output is a probability. Accuracy discards how confident each forecast was. Examine calibration and stability across market periods. Keep every model family eligible until development results are available.

## 002 · Timing and execution

Use the completed close as the target reference. Preserve the decision timestamp and earliest possible entry separately so P4 can account for overnight gaps.

## 003 · Publication

Use original synthetic examples in public builds. Keep private inputs and derived artifacts local. Review applicable permissions before any change in publication scope.

## 004 · Close the Upstox pilot

The current feed alone cannot establish the evidence required by the [frozen protocol](research-protocol.md). Preserve the existing private snapshots for comparison. End routine provider probes and keep all real training and prediction exports on hold. Seek independently authorized daily records and action history through the [NSE research route](upstox-decision.md). A matching monthly factor cannot reopen admission. The public demonstration and the uncertainty study remain synthetic.
