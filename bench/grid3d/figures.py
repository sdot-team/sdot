"""Figures of the ring-1 cells of a 3D grid ( `geom.cpp` ): a real cell, its 8 octant pieces, and the two shapes of an octant piece.

    micromamba run -n 3d-env python figures.py PSI_FILE N OUT_DIR
"""
import sys
import numpy as np
import matplotlib
matplotlib.use( "Agg" )
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import HalfspaceIntersection

KIND_COLOR = { 1: "#4c78a8", 2: "#f58518", 3: "#e45756", 0: "#bbbbbb" }

def dirs():
    return [ ( a, b, c ) for a in ( -1, 0, 1 ) for b in ( -1, 0, 1 ) for c in ( -1, 0, 1 ) if ( a, b, c ) != ( 0, 0, 0 ) ]

def inside( hs ):
    """a point well inside { A x + b <= 0 } ( the Chebyshev centre )"""
    from scipy.optimize import linprog
    A, b = hs[ :, :3 ], hs[ :, 3 ]
    nrm = np.linalg.norm( A, axis = 1 )
    r = linprog( [ 0, 0, 0, -1 ], A_ub = np.c_[ A, nrm ], b_ub = -b, bounds = [ ( None, None ) ] * 3 + [ ( 0, None ) ] )
    return r.x[ :3 ]

def polytope( planes ):
    """planes: [ ( n, h, tag ) ], n . x <= h; the faces as ( polygon, tag )"""
    hs = np.array( [ [ *n, -h ] for n, h, _ in planes ], dtype = float )
    pts = HalfspaceIntersection( hs, inside( hs ) ).intersections
    faces = []
    for n, h, tag in planes:
        n = np.asarray( n, dtype = float )
        on = pts[ np.abs( pts @ n - h ) < 1e-9 * max( 1, abs( h ) ) ]
        on = np.unique( np.round( on, 12 ), axis = 0 )
        if len( on ) < 3:
            continue
        c = on.mean( 0 )
        e1 = on[ 0 ] - c
        e1 /= np.linalg.norm( e1 ) + 1e-300
        e2 = np.cross( n / np.linalg.norm( n ), e1 )
        ang = np.arctan2( ( on - c ) @ e2, ( on - c ) @ e1 )
        poly = on[ np.argsort( ang ) ]
        # ( area: skip the degenerate faces )
        ar = 0.5 * np.linalg.norm( sum( np.cross( poly[ i ], poly[ ( i + 1 ) % len( poly ) ] ) for i in range( len( poly ) ) ) )
        if ar > 1e-9:
            faces.append( ( poly, tag ) )
    return faces

def draw( ax, faces, shift = ( 0, 0, 0 ), alpha = 0.85, lw = 0.6 ):
    for poly, tag in faces:
        col = KIND_COLOR[ tag if isinstance( tag, int ) else tag[ 0 ] ]
        ax.add_collection3d( Poly3DCollection( [ poly + np.asarray( shift ) ], facecolor = col, edgecolor = "k", linewidths = lw, alpha = alpha ) )

def setup( ax, lim, title ):
    ax.set_xlim( -lim, lim ); ax.set_ylim( -lim, lim ); ax.set_zlim( -lim, lim )
    ax.set_box_aspect( ( 1, 1, 1 ) ); ax.set_axis_off(); ax.view_init( 22, 35 )
    ax.set_title( title, fontsize = 10, color = "w" )

def main():
    psi_file, N, out = sys.argv[ 1 ], int( sys.argv[ 2 ] ), sys.argv[ 3 ]
    D = dirs()
    if psi_file.startswith( "quad" ):
        # psi( e ) = alpha ( e1 e2 + e1 e3 + e2 e3 ): alpha < 0: 3 octants of 8 not submodular
        a12, a13, a23 = ( float( x ) for x in psi_file.split( ":" )[ 1 ].split( "," ) )
        psi = { e: a12 * e[ 0 ] * e[ 1 ] + a13 * e[ 0 ] * e[ 2 ] + a23 * e[ 1 ] * e[ 2 ] for e in D }
        sys.argv[ 4 ] = "0"
        Hc = { e: 0.5 * ( sum( x * x for x in e ) - psi[ e ] ) for e in D }
        return figure( Hc, D, out, 1.0, "une cellule ring-1, psi quadratique croisé" )
    psi = np.fromfile( psi_file ).reshape( N, N, N )
    best, best_v = None, -1
    # a cell inside, without mixed plane, with the largest violation of submodularity
    for a in range( 6, N - 6, 3 ):
        for b in range( 6, N - 6, 3 ):
            for c in range( 6, N - 6, 3 ):
                H = { e: 0.5 * ( sum( x * x for x in e ) + psi[ a, b, c ] - psi[ a + e[ 0 ], b + e[ 1 ], c + e[ 2 ] ] ) for e in D }
                ctr = np.array( [ 0.5 * ( H[ tuple( np.eye( 3, dtype = int )[ d ] ) ] - H[ tuple( -np.eye( 3, dtype = int )[ d ] ) ] ) for d in range( 3 ) ] )
                Hc = { e: H[ e ] - np.dot( e, ctr ) for e in D }
                ok, vmax = True, 0
                for s in [ ( sa, sb, sc ) for sa in ( -1, 1 ) for sb in ( -1, 1 ) for sc in ( -1, 1 ) ]:
                    def h( m ): return Hc[ tuple( s[ d ] if m >> d & 1 else 0 for d in range( 3 ) ) ]
                    f1 = min( h( 1 ), h( 3 ), h( 5 ), h( 7 ) ); f2 = min( h( 2 ), h( 3 ), h( 6 ), h( 7 ) ); f3 = min( h( 4 ), h( 5 ), h( 6 ), h( 7 ) )
                    f12 = min( h( 3 ), h( 7 ), f1 + f2 ); f13 = min( h( 5 ), h( 7 ), f1 + f3 ); f23 = min( h( 6 ), h( 7 ), f2 + f3 )
                    f123 = min( h( 7 ), f12 + f3, f13 + f2, f23 + f1, 0.5 * ( f12 + f13 + f23 ) )
                    F = { 1: f1, 2: f2, 3: f12, 4: f3, 5: f13, 6: f23, 7: f123 }
                    for e in D:
                        P = sum( ( e[ d ] == s[ d ] ) << d for d in range( 3 ) ); M = sum( ( e[ d ] == -s[ d ] ) << d for d in range( 3 ) )
                        if P and M and F[ P ] > Hc[ e ] + 1e-12: ok = False
                    vmax = max( vmax, f1 + f123 - f12 - f13, f2 + f123 - f12 - f23, f3 + f123 - f13 - f23 )
                if ok and vmax > best_v:
                    best, best_v = ( a, b, c, Hc ), vmax
    a, b, c, Hc = best
    print( "cell", a, b, c, "max violation", best_v )
    # ( amplify what is not linear, the shape keeps its type: the part of h beyond |e|^2 / 2 times k )
    dev = max( abs( Hc[ e ] - 0.5 * sum( x * x for x in e ) ) for e in D )
    k = float( sys.argv[ 4 ] ) / dev if len( sys.argv ) > 4 else 1.0
    print( "max deviation", dev, "amplification", k )
    figure( Hc, D, out, k, "la cellule ring-1 ( écarts à la grille ×%.0f )" % k )

def figure( Hc, D, out, k, title ):
    Ha = { e: 0.5 * sum( x * x for x in e ) + k * ( Hc[ e ] - 0.5 * sum( x * x for x in e ) ) for e in D }
    planes = [ ( e, Ha[ e ], sum( map( abs, e ) ) ) for e in D ]
    faces = polytope( planes )

    plt.style.use( "dark_background" )
    fig = plt.figure( figsize = ( 13, 4.6 ) )
    ax = fig.add_subplot( 1, 3, 1, projection = "3d" )
    draw( ax, faces )
    setup( ax, 0.75, title )
    ax = fig.add_subplot( 1, 3, 2, projection = "3d" )
    for s in [ ( sa, sb, sc ) for sa in ( -1, 1 ) for sb in ( -1, 1 ) for sc in ( -1, 1 ) ]:
        oct_planes = planes + [ ( tuple( -s[ d ] if d == i else 0 for d in range( 3 ) ), 0.0, 0 ) for i in range( 3 ) ]
        hs = np.array( [ [ *n, -h ] for n, h, _ in oct_planes ], dtype = float )
        inner = inside( hs )
        try:
            pts = HalfspaceIntersection( hs, inner ).intersections
        except Exception:
            continue
        sub = []
        for n, h, tag in oct_planes:
            n = np.asarray( n, dtype = float )
            on = pts[ np.abs( pts @ n - h ) < 1e-9 ]
            on = np.unique( np.round( on, 12 ), axis = 0 )
            if len( on ) < 3: continue
            cc = on.mean( 0 ); e1 = on[ 0 ] - cc; e1 /= np.linalg.norm( e1 ) + 1e-300; e2 = np.cross( n / np.linalg.norm( n ), e1 )
            poly = on[ np.argsort( np.arctan2( ( on - cc ) @ e2, ( on - cc ) @ e1 ) ) ]
            sub.append( ( poly, tag ) )
        def h( m ): return Ha[ tuple( s[ d ] if m >> d & 1 else 0 for d in range( 3 ) ) ]
        f1 = min( h( 1 ), h( 3 ), h( 5 ), h( 7 ) ); f2 = min( h( 2 ), h( 3 ), h( 6 ), h( 7 ) ); f3 = min( h( 4 ), h( 5 ), h( 6 ), h( 7 ) )
        f12 = min( h( 3 ), h( 7 ), f1 + f2 ); f13 = min( h( 5 ), h( 7 ), f1 + f3 ); f23 = min( h( 6 ), h( 7 ), f2 + f3 )
        f123 = min( h( 7 ), f12 + f3, f13 + f2, f23 + f1, 0.5 * ( f12 + f13 + f23 ) )
        bad = max( f1 + f123 - f12 - f13, f2 + f123 - f12 - f23, f3 + f123 - f13 - f23 ) > 1e-12
        draw( ax, sub, shift = 0.22 * np.array( s ), lw = 1.6 if bad else 0.4 )
        if bad:
            ax.text( *( 0.62 * np.array( s, dtype = float ) ), "v>0", color = "w", fontsize = 8 )
    setup( ax, 0.95, "les 8 morceaux d'octant ( écartés )" )
    ax = fig.add_subplot( 1, 3, 3, projection = "3d" )
    # the two shapes of an octant piece ( synthetic f, octant coordinates )
    def piece( f, shift ):
        f1, f2, f3, f12, f13, f23, f123 = f
        pl = [ ( ( 1, 0, 0 ), f1, 1 ), ( ( 0, 1, 0 ), f2, 1 ), ( ( 0, 0, 1 ), f3, 1 ), ( ( 1, 1, 0 ), f12, 2 ), ( ( 1, 0, 1 ), f13, 2 ), ( ( 0, 1, 1 ), f23, 2 ), ( ( 1, 1, 1 ), f123, 3 ),
               ( ( -1, 0, 0 ), 0.0, 0 ), ( ( 0, -1, 0 ), 0.0, 0 ), ( ( 0, 0, -1 ), 0.0, 0 ) ]
        hs = np.array( [ [ *n, -h ] for n, h, _ in pl ], dtype = float )
        pts = HalfspaceIntersection( hs, inside( hs ) ).intersections
        out = []
        for n, h, tag in pl:
            n = np.asarray( n, dtype = float )
            on = np.unique( np.round( pts[ np.abs( pts @ n - h ) < 1e-9 ], 12 ), axis = 0 )
            if len( on ) < 3: continue
            cc = on.mean( 0 ); e1 = on[ 0 ] - cc; e1 /= np.linalg.norm( e1 ); e2 = np.cross( n / np.linalg.norm( n ), e1 )
            out.append( ( on[ np.argsort( np.arctan2( ( on - cc ) @ e2, ( on - cc ) @ e1 ) ) ], tag ) )
        draw( ax, out, shift = shift, lw = 0.6 )
    piece( ( 1, 1, 1, 1.5, 1.5, 1.5, 1.9 ), ( -1.6, 0.6, 0 ) )
    piece( ( 1, 1, 1, 1.5, 1.5, 2.0, 2.4 ), ( 0.6, -1.6, 0 ) )
    setup( ax, 1.6, "un morceau d'octant, ses deux formes" )
    fig.text( 0.765, 0.33, "v₁ > 0 : coin réduit,\nfaces d'arête entaillées", ha = "center", fontsize = 9, color = "w" )
    fig.text( 0.925, 0.33, "sous-modulaire\n( polymatroïde )", ha = "center", fontsize = 9, color = "w" )
    fig.text( 0.5, 0.02, "bleu : plans de face   orange : plans d'arête   rouge : plan de coin   gris : murs de l'octant ( internes )",
              ha = "center", fontsize = 9, color = "w" )
    fig.savefig( f"{ out }/cellule3d.png", dpi = 130, facecolor = "#000", bbox_inches = "tight" )

main()
