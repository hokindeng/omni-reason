# Navigation graphics

**“Reuse the project’s compact navigation labels to link readers to the right resource or workflow.”**

Compact SVG link labels used by the documentation and the HF model card.
The five primary links share a 32 px height, rounded corners, a subtle tonal
gradient and consistent line icons. Their distinct colors are blue (Code),
violet (Model), green (Data), amber (Benchmark) and rose (Paper). Text labels and
icons identify every destination without relying on color alone, and each link
has an accessible label.

The GitHub homepage links Model to Hugging Face, Data and Benchmark to Platform,
and Paper to the paper page, which also supplies the citation. It omits the
redundant Code link. The HF card adds Code, which links to this GitHub
repository, before the other four.

The model title is centered independently of Platform, which sits at the right
as a separate monochrome pill with an outbound arrow (`platform.svg`). It links
to [Platform](https://platform.omni-reason.com/), which is free for
non-commercial research. A transparent, decorative spacer balances GitHub's
title row because GitHub strips custom layout styles; HF uses equal left and
right grid columns. Keep the spacer's displayed width equal to the Platform
button.

HF cards use a wrapping flex row with adjacent links on one HTML line. Keep the
container, links and images together: styling only the images does not prevent
the host renderer from separating the links. GitHub uses its native inline image
rendering. Narrow screens may wrap the row.
No external badge service, emoji, status claim or script is required.
