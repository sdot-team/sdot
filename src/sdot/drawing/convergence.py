"""The curves of a solver, alone in their page."""
from pathlib import Path


def write_convergence( series, path, title = "convergence", xlabel = "iteration", ylabel = "residual", log_y = True, **page ):
    """`series`: `{ name: [ y0, y1, ... ] }`, or `{ name: [ ( x0, y0 ), ... ] }` when the steps do not follow each other. Writes a directory that any HTTP server shows, and returns it. `page`: see `Visualizer.write_view`.

    On a log scale, the slope says how it converges: a line for a descent, a line that dives for Newton."""
    import sviz

    with sviz.View( path, title, **{ "theme": "auto", **page } ) as view:
        chart = view.chart( title, log = log_y, xlabel = xlabel, ylabel = ylabel )
        for name, values in series.items():
            xy = [ tuple( v ) if isinstance( v, ( tuple, list ) ) else ( k, v ) for k, v in enumerate( values ) ]
            chart.line( str( name ) ).set( [ float( x ) for x, _ in xy ], [ float( y ) for _, y in xy ] )
    return view.path


def write_convergence_html( series, out_path, **options ):
    """`write_convergence`, in the directory `x.view` for `x.html`"""
    return write_convergence( series, Path( out_path ).with_suffix( ".view" ), **options )
