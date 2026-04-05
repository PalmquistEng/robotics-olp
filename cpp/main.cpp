#include <QGuiApplication>
#include "qt_window.h"

int main(int argc, char** argv) {
    QGuiApplication app(argc, argv);

    QtBgfxWindow window;
    window.show();

    return app.exec();
}
