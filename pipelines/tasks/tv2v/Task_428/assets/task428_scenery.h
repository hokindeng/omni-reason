#pragma once
// Authored vector scenery. No gameplay, entity or camera mutations.
#include "task428_desert_background.h"
#include <string>
#include <tuple>

inline QColor task428_ground(int domain) {
    const char *colors[] = {"#ffffff", "#dfb66e", "#dbeef1", "#a7b779", "#a8aaa1"};
    return QColor(colors[domain]);
}

inline void task428_tree(QPainter &p, double x, double y, double s, int domain) {
    if (domain == 1) { task428_dry_shrub(p, x, y, s); return; }
    p.save(); p.translate(x, y); p.scale(s, s); p.setPen(Qt::NoPen);
    p.fillRect(QRectF(-7, -100, 14, 103), QColor("#766046"));
    if (domain == 2) {
        for (int k=0; k<3; k++) {
            QPolygonF fir; fir << QPointF(0,-176+k*39) << QPointF(-48+k*5,-83+k*36) << QPointF(48-k*5,-83+k*36);
            p.setBrush(QColor(k%2 ? "#638f94" : "#49777c")); p.drawPolygon(fir);
            QPolygonF snow; snow << QPointF(0,-176+k*39) << QPointF(-18,-143+k*39) << QPointF(19,-143+k*39);
            p.setBrush(QColor("#f3faf9")); p.drawPolygon(snow);
        }
    } else if (domain == 3) {
        const char *leaves[] = {"#c37d42", "#e0a64e", "#b76439"};
        for (int k=0; k<3; k++) {p.setBrush(QColor(leaves[k])); p.drawEllipse(QPointF((k-1)*31,-116-(k==1?31:0)),48,53);}
    } else {
        p.fillRect(QRectF(-24,-172,48,172),QColor("#7b8887"));
        p.fillRect(QRectF(-34,-174,68,18),QColor("#bf8c5c"));
        p.fillRect(QRectF(-20,-87,40,12),QColor("#d7c796"));
    }
    p.restore();
}

inline std::shared_ptr<QImage> task428_surface(const QImage *source, int domain) {
    static std::map<std::pair<qint64,int>,std::shared_ptr<QImage>> cache;
    auto key=std::make_pair(source->cacheKey(),domain);
    if(cache.count(key))return cache.at(key);
    auto out=std::make_shared<QImage>(source->size(),QImage::Format_ARGB32);
    out->fill(task428_ground(domain));
    QPainter p(out.get()); p.setRenderHint(QPainter::Antialiasing,true);
    p.scale(out->width()/100.0,out->height()/100.0);
    QPainterPath seam;
    if(domain==1) {
        seam.moveTo(9,0); seam.lineTo(27,28); seam.lineTo(14,51); seam.lineTo(38,73); seam.lineTo(32,100);
        seam.moveTo(27,28); seam.lineTo(67,19); seam.lineTo(96,43); seam.moveTo(38,73); seam.lineTo(81,66);
        p.setPen(QPen(QColor("#997342"),3));p.drawPath(seam);
    } else if(domain==2) {
        QPolygonF ice; ice<<QPointF(3,72)<<QPointF(42,7)<<QPointF(73,40)<<QPointF(96,91);
        p.setPen(Qt::NoPen);p.setBrush(QColor("#92bfc8"));p.drawPolygon(ice);
        p.setPen(QPen(QColor("#f5fcfc"),4));p.drawLine(QPointF(42,7),QPointF(49,87));
    } else if(domain==3) {
        p.setPen(QPen(QColor("#67805b"),3));
        for(int k=0;k<4;k++) { QPainterPath vine;vine.moveTo(7+k*22,103);vine.cubicTo(-4+k*22,77,35+k*22,51,14+k*22,-3);p.drawPath(vine); }
        p.setPen(Qt::NoPen);p.setBrush(QColor("#d5b77a"));p.drawEllipse(QRectF(36,43,19,8));
    } else {
        p.setPen(QPen(QColor("#718080"),4));p.drawRoundedRect(QRectF(7,9,85,82),6,6);
        p.setPen(Qt::NoPen);p.setBrush(QColor("#d5d1b5"));
        p.drawEllipse(QPointF(16,20),4,4);p.drawEllipse(QPointF(83,80),4,4);
        p.setPen(QPen(QColor("#9d7b51"),5));p.drawLine(QPointF(26,75),QPointF(75,24));
    }
    p.end();
    // Preserve the exact original alpha/cell silhouette and thus all occlusion boundaries.
    for(int y=0;y<out->height();y++) for(int x=0;x<out->width();x++) {
        const auto c=out->pixel(x,y);out->setPixel(x,y,qRgba(qRed(c),qGreen(c),qBlue(c),qAlpha(source->pixel(x,y))));
    }
    cache[key]=out;return out;
}

inline bool task428_topdown(const std::string &game) {
    return game=="chaser"||game=="dodgeball"||game=="fruitbot"||game=="heist"||game=="leaper"||game=="maze";
}

inline std::shared_ptr<QImage> task428_plate(const QImage *source,int domain,const std::string &game) {
    if(domain==1 && !task428_topdown(game)) return task428_desert_plate(source->width(),source->height());
    static std::map<std::tuple<int,int,int,std::string>,std::shared_ptr<QImage>> cache;
    auto key=std::make_tuple(source->width(),source->height(),domain,game);
    if(cache.count(key)) return cache.at(key);
    const int factor=std::max(1,std::max((512+source->width()-1)/source->width(),(512+source->height()-1)/source->height()));
    auto out=std::make_shared<QImage>(source->width()*factor,source->height()*factor,QImage::Format_RGB32);
    QPainter p(out.get());p.setRenderHint(QPainter::Antialiasing,true);
    p.scale(out->height()/1000.0,out->height()/1000.0);
    const double width=1000.0*out->width()/out->height();
    if(task428_topdown(game)) {
        p.fillRect(QRectF(0,0,width,1000),task428_ground(domain));
        // Irregular patches and loose stones rather than an imposed cell/grid overlay.
        for(int k=0;k<55;k++) {
            const double x=(k*173+31)%int(width), y=(k*k*37+81)%1000;
            p.setPen(Qt::NoPen);p.setBrush(task428_ground(domain).darker(108+(k%4)*3));
            p.drawEllipse(QRectF(x,y,29+(k%5)*9,11+(k%3)*7));
            p.setPen(QPen(task428_ground(domain).lighter(120),2));p.drawLine(QPointF(x+7,y+3),QPointF(x+18,y+7));
        }
    } else {
        const char *sky[] = {"#ffffff","#90c9dc","#92bacf","#c8d8c0","#d5d5bf"};
        p.fillRect(QRectF(0,0,width,1000),QColor(sky[domain]));
        p.setPen(Qt::NoPen);
        for(int layer=0;layer<3;layer++) {
            QPainterPath hills;hills.moveTo(-20,700);
            for(int k=0;k<int(width/210)+2;k++) {
                const double x=k*210;
                if(domain==2){hills.lineTo(x+83,245+layer*120+(k%2)*90);hills.lineTo(x+210,655+layer*60);}
                else if(domain==3){hills.cubicTo(x+10,415+layer*130,x+105,430+layer*115,x+210,650+layer*60);}
                else {hills.lineTo(x,480+layer*115);hills.lineTo(x+25,370+layer*120);hills.lineTo(x+130,370+layer*120);hills.lineTo(x+135,640+layer*70);}
            }
            hills.lineTo(width+20,1020);hills.lineTo(-20,1020);hills.closeSubpath();
            const char *colors[3][3]={{"#7298ae","#a9c8d5","#e6f2f3"},{"#859a75","#718958","#c0bc7e"},{"#a6afa6","#869590","#c1baa1"}};
            p.fillPath(hills,QColor(colors[domain-2][layer]));
        }
        if(domain==2) {
            p.setBrush(QColor("#f5faf9"));
            for(int k=0;k<5;k++){QPolygonF cap;cap<<QPointF(83+k*210,245+(k%2)*90)<<QPointF(49+k*210,330+(k%2)*90)<<QPointF(104+k*210,312+(k%2)*90);p.drawPolygon(cap);}
        }
        p.fillRect(QRectF(0,916,width,100),task428_ground(domain));
        task428_tree(p,330,941,1.20,domain);task428_tree(p,655,894,0.82,domain);task428_tree(p,31,943,0.72,domain);
        QPolygonF stone;stone<<QPointF(470,928)<<QPointF(475,884)<<QPointF(511,850)<<QPointF(550,880)<<QPointF(559,920);
        p.setBrush(QColor(domain==2?"#9bc6d2":domain==3?"#b88658":"#849493"));p.drawPolygon(stone);
        if(domain==3) {p.setBrush(QColor("#dfbe7f"));p.drawEllipse(QRectF(477,850,69,25));}
        p.save();p.translate(895,875);
        p.setBrush(QColor(domain==2?"#9a8063":domain==3?"#b38a5e":"#7d9290"));p.drawRect(QRectF(-59,-62,122,90));
        if(domain==2){QPolygonF roof;roof<<QPointF(-77,-61)<<QPointF(0,-113)<<QPointF(79,-61);p.setBrush(QColor("#f0f6f4"));p.drawPolygon(roof);}
        else if(domain==3){p.setPen(QPen(QColor("#715c45"),8));p.drawLine(QPointF(-70,-5),QPointF(77,-5));p.drawLine(QPointF(-40,-75),QPointF(-40,30));p.drawLine(QPointF(40,-75),QPointF(40,30));}
        else{p.setPen(QPen(QColor("#e0c078"),8));p.drawLine(QPointF(-53,20),QPointF(55,-51));p.drawLine(QPointF(-51,-51),QPointF(55,20));}
        p.restore();
    }
    p.end();cache[key]=out;return out;
}
