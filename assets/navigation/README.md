# Navigation graphics

**“Reuse the project’s compact navigation labels to link readers to the right resource or workflow.”**

Compact SVG link labels used by the English and Chinese documentation.
The five primary links share a 32 px height, rounded corners, a subtle tonal
gradient and consistent line icons. Their distinct colors are blue (Code),
violet (Model), green (Data), amber (Benchmark) and rose (Paper). Text labels and
icons identify every destination without relying on color alone. English and
Chinese variants use the same design, with accessible labels on each link.
The HF resource row links to Code on GitHub, then Model, Data and Benchmark on
HF, followed by Paper, whose destination also supplies the citation. GitHub
omits the redundant Code link and shows the other four resources. The model
title is centered independently of Platform, which sits at the right as a
separate monochrome pill with an outbound arrow. A transparent, decorative
spacer balances GitHub's title row because GitHub strips custom layout styles;
HF uses equal left and right grid columns. Keep the spacer's displayed width
equal to the Platform button, including in the Chinese variant.
Platform is free for non-commercial research.
While deployment is pending, its button leads to the Model guide's availability notice.
Action links in the guides lead directly to runnable GitHub workflows.
The Chinese review labels lead to their corresponding Chinese guides or card
manuscripts; Code leads to the Chinese getting-started guide.
Switch that link to the service only after the hosted entry has been verified.
HF cards use a wrapping flex row with adjacent links on one HTML line. Keep the
container, links and images together: styling only the images does not prevent
the host renderer from separating the links. GitHub uses its native inline image
rendering. Narrow screens may wrap the row.
No external badge service, emoji, status claim or script is required.
