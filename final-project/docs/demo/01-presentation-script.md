# Think Outside the Bounding Box — vlog script

**ON CAMERA.**

"Can you tell standing, sitting, bending, and lying apart from a silhouette alone? That's the question behind Think Outside the Bounding Box. I compared a small neural network with four hand-crafted shape descriptors, and I'll show you what I found and where the evidence stops."

**CUT TO:** the project page at the top (`#project`).

"The public Silhouettes for Human Posture Recognition dataset gives me four labelled poses. Before splitting, I grouped near-duplicate masks so a near-twin can't land in training while its copy sits in the test set. Every claim here links to a repository record you can check."

**CUT TO:** methodology, the normalisation room, and the compare wall (`#methodology`, `#apparatus`).

"Here's where the name comes from. A camera can see a player anywhere in the frame, at any size. The pipeline crops the figure to its bounding box. It pads the shorter side so the silhouette doesn't stretch, then resizes every mask to a square. That removes position and scale, so the network works from pose alone. The two arms are separate tests. A fine-tuned MobileNetV3-Small classifies the pose, and four descriptors look for the closest training mask. No overlap score goes into the network. On the compare wall, slide one mask onto the other. Raw and aligned overlap are almost tied, but alignment changes what the number means."

**CUT TO:** the replay rail (`#replay`), frame 06 paused.

"Here's the replay rail, my honesty instrument. Forty-eight held-out frames, played back with saved predictions. No live model, no camera. The network got forty-three of them right. Frame six is the useful failure: it calls a sitting frame lying, with high confidence, above the cutoff. That's why the live viewer refuses to guess below it. The replay shows saved predictions, not smoothed ones. Every frame is a demo, not a measured result."

**CUT TO:** the results wall (`#results`).

"Every figure on the results wall comes from a script and a run record. On five grouped folds, the network beats all four descriptors on every fold, about five points ahead of the strongest one. The final single-split model lands at the same level. I searched twenty-four training recipes on three seeds each. The selected recipe led every fold, but that doesn't show it's generally better. With the cutoff on, the calibrated model keeps most test frames and removes most mistakes. It raises accuracy on what it keeps. The cost is the frames it leaves unanswered."

**CUT TO:** ethics, discussion, and the limitations door (`#ethics`, `#limitations`).

"Now, what the result doesn't support. The split holds out near-duplicate groups, not people, so what it does on an unseen body is unknown. The dataset is CC BY four point zero with no visible faces. Its record doesn't tell me how the photographs were taken or whether the subjects consented. No webcam accuracy exists: the camera viewer is a prototype, and the replay uses public data. The adaptation sweep used labelled frames from other groups in the same dataset, not webcam or personal recordings. It didn't show a gain. This is a dataset comparison, not a validated monitoring system."

**CUT TO:** Installation and sources (`#installation`, `#sources`), then **ON CAMERA** for the close.

"Everything is reproducible from the final-project folder. The README, proposal, and progress report hold the setup and full tables. The training command needs the dataset manifest. The takeaway is narrow: on these grouped folds, the network leads the four descriptors, and the grouping makes that comparison credible. The limits matter as much as the score. Thanks for watching."
