#pragma once
// Task 428 correction feasibility fixture. New scenery, never a color filter.
// Gameplay objects are still drawn by the unmodified foreground renderer.
#include <QImage>
#include <QLinearGradient>
#include <QPainter>
#include <QPainterPath>
#include <QPolygonF>
#include <algorithm>
#include <map>
#include <memory>

inline void task428_dry_shrub(QPainter &p, double x, double y, double scale) {
    p.save(); p.translate(x, y); p.scale(scale, scale);
    p.setPen(QPen(QColor("#76563c"), 5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.setBrush(Qt::NoBrush);
    QPainterPath branches;
    branches.moveTo(0, 0); branches.cubicTo(-7, -29, 9, -61, -1, -98);
    branches.moveTo(0, -29); branches.lineTo(-29, -53); branches.lineTo(-40, -78);
    branches.moveTo(-27, -51); branches.lineTo(-51, -56);
    branches.moveTo(2, -48); branches.lineTo(28, -71); branches.lineTo(31, -92);
    branches.moveTo(18, -63); branches.lineTo(45, -64);
    branches.moveTo(-2, -72); branches.lineTo(-21, -91);
    p.drawPath(branches); p.restore();
}

inline std::shared_ptr<QImage> task428_desert_plate(int source_width, int source_height) {
    // Preserve the source background aspect ratio and its existing camera mapping.
    static std::map<std::pair<int, int>, std::shared_ptr<QImage>> cache;
    auto key = std::make_pair(source_width, source_height);
    auto found = cache.find(key);
    if (found != cache.end()) return found->second;
    const int factor = std::max(1, std::max((512 + source_width - 1) / source_width,
                                         (512 + source_height - 1) / source_height));
    auto out = std::make_shared<QImage>(source_width * factor, source_height * factor, QImage::Format_RGB32);
    QPainter p(out.get());
    p.setRenderHint(QPainter::Antialiasing, true);
    // Anchor authored props in world-height units, matching the source's square
    // visible world rather than stretching them across the wider background.
    p.scale(out->height() / 1000.0, out->height() / 1000.0);
    QLinearGradient sky(0, 0, 0, 700);
    sky.setColorAt(0, QColor("#78bfd3")); sky.setColorAt(1, QColor("#f4deac"));
    p.fillRect(QRectF(0, 0, 1000.0 * out->width() / out->height(), 1000), sky);
    p.setPen(Qt::NoPen); p.setBrush(QColor("#fff0b1")); p.drawEllipse(QPointF(812, 128), 58, 58);

    // Distant mesas and rounded dunes replace the underwater silhouettes entirely.
    QPainterPath mesas; mesas.moveTo(0, 516); mesas.lineTo(98, 377);
    mesas.lineTo(137, 376); mesas.lineTo(168, 281); mesas.lineTo(264, 283);
    mesas.lineTo(290, 406); mesas.lineTo(359, 427); mesas.lineTo(406, 503);
    mesas.lineTo(583, 492); mesas.lineTo(641, 360); mesas.lineTo(749, 359);
    mesas.lineTo(788, 466); mesas.lineTo(877, 424); mesas.lineTo(940, 478);
    mesas.lineTo(1000, 471); mesas.lineTo(2200, 471); mesas.lineTo(2200, 720); mesas.lineTo(0, 720); mesas.closeSubpath();
    p.fillPath(mesas, QColor("#cc9d79"));
    QPainterPath distant; distant.moveTo(-30, 595); distant.cubicTo(215, 338, 322, 454, 543, 582);
    distant.cubicTo(739, 670, 842, 432, 1030, 515); distant.lineTo(2200, 515); distant.lineTo(2200, 1000);
    distant.lineTo(-30, 1000); distant.closeSubpath(); p.fillPath(distant, QColor("#e6c178"));
    QPainterPath dune; dune.moveTo(-20, 710); dune.cubicTo(226, 770, 443, 435, 692, 618);
    dune.cubicTo(788, 680, 908, 698, 1020, 667); dune.lineTo(2200, 667); dune.lineTo(2200, 1000);
    dune.lineTo(-20, 1000); dune.closeSubpath(); p.fillPath(dune, QColor("#dca453"));
    QPainterPath sunface; sunface.moveTo(-20, 710); sunface.cubicTo(226, 770, 443, 435, 692, 618);
    sunface.cubicTo(446, 536, 330, 779, -20, 796); sunface.closeSubpath();
    p.fillPath(sunface, QColor("#f4d485"));
    QPainterPath foreground; foreground.moveTo(-10, 865);
    foreground.cubicTo(179, 875, 239, 910, 392, 878);
    foreground.cubicTo(618, 826, 783, 886, 1010, 850);
    foreground.lineTo(2200, 850); foreground.lineTo(2200, 1010); foreground.lineTo(-10, 1010); foreground.closeSubpath();
    p.fillPath(foreground, QColor("#edc77c"));

    // Sparse irregular sand ripples, intentionally not a repeated grid or crosshatch.
    p.setPen(QPen(QColor("#d4aa65"), 3, Qt::SolidLine, Qt::RoundCap));
    QPainterPath ripples;
    ripples.moveTo(15, 920); ripples.cubicTo(58, 908, 94, 935, 139, 923);
    ripples.moveTo(395, 948); ripples.cubicTo(433, 927, 470, 944, 518, 931);
    ripples.moveTo(655, 981); ripples.cubicTo(711, 958, 760, 976, 792, 966);
    ripples.moveTo(867, 924); ripples.cubicTo(896, 913, 935, 931, 979, 916);
    p.drawPath(ripples); p.setPen(Qt::NoPen);

    p.setBrush(QColor("#d3ab6c"));
    p.drawEllipse(QRectF(240, 936, 198, 30)); p.drawEllipse(QRectF(614, 876, 100, 18));
    task428_dry_shrub(p, 330, 939, 1.45);
    task428_dry_shrub(p, 657, 884, 0.76);
    task428_dry_shrub(p, 28, 939, 0.66);

    // Coral becomes a distinctly angular sandstone group at the same scenery anchor.
    QPolygonF rock;
    rock << QPointF(469, 923) << QPointF(479, 875) << QPointF(513, 844)
         << QPointF(544, 865) << QPointF(558, 919) << QPointF(527, 934);
    p.setBrush(QColor("#b97743")); p.drawPolygon(rock);
    QPolygonF rocklight;
    rocklight << QPointF(479, 875) << QPointF(513, 844) << QPointF(522, 898) << QPointF(469, 923);
    p.setBrush(QColor("#d99856")); p.drawPolygon(rocklight);

    // Tube-like props become dry weathered wooden debris, with a changed outline.
    p.save(); p.translate(752, 934); p.rotate(-13);
    p.fillRect(QRectF(-35, -67, 19, 70), QColor("#9e7045"));
    p.fillRect(QRectF(-18, -83, 17, 86), QColor("#be8c53"));
    p.fillRect(QRectF(2, -53, 18, 59), QColor("#916440")); p.restore();

    // The decorative anchor is replaced by a weathered crate, not recolored as an anchor.
    p.save(); p.translate(902, 846); p.rotate(7);
    p.fillRect(QRectF(-64, -53, 124, 91), QColor("#99714b"));
    p.setPen(QPen(QColor("#775337"), 4));
    for (int x = -42; x <= 42; x += 28) p.drawLine(QPointF(x, -50), QPointF(x, 33));
    p.setPen(QPen(QColor("#c39861"), 11));
    p.drawRect(QRectF(-62, -51, 119, 86));
    p.drawLine(QPointF(-57, 29), QPointF(50, -45)); p.restore();
    p.end(); cache[key] = out; return out;
}
