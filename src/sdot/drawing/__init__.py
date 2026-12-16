"""How the objects of sdot are seen. `Visualizer` collects what they draw, frame by frame, and gives it to the page ( a view of `sviz` ) or to ParaView.

    Visualizer.py    what one calls: options, `add_points`, `add_edges`, `add_faces`, `add_polytope`, `new_frame`, the outputs
    Displayable.py   `show`, `write_view`, ... for every class that has an `add_to_viz`
    convergence.py   a chart of residuals, alone in its page

    Frame.py         what is drawn at one instant
    Palette.py       the colours, as numbers
    Flat.py          all the frames as single arrays, what the tests and ParaView read
    ViewWriter.py    frames -> sviz
    vtk_writer.py    frames -> ParaView
    polytope.py      half-spaces -> vertices, edges, faces
"""
