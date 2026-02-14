from cad import create_box
from viewer import PandaViewer


def main():
    # Create OpenCascade shape
    shape = create_box()

    # Launch Panda3D viewer with that shape
    app = PandaViewer(shape)
    app.run()


if __name__ == "__main__":
    main()
