#include <QGuiApplication>
#include "render/viewport.h"

int main(int argc, char** argv) {
    QGuiApplication app(argc, argv);

    Viewport viewport;
    viewport.show();

    return app.exec();
}
