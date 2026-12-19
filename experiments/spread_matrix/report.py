"""The page of the report, from the rows of every run of `sweep.py`: `python report.py RUNS_DIR` ( `errand runs path` )"""

import json
import os
import sys
from pathlib import Path

import numpy

sys.path.insert( 0, os.path.expanduser( "~/.claude/skills/page" ) )
from page import Page

ROOT = Path( __file__ ).resolve().parents[ 2 ]
HERE = "experiments/spread_matrix"
NEW = "anchor = 1, local = True"
RMS = "travelled( 1, 0.5, 1e-2, norm = 'walk_rms' )"
CHOSEN = f"{ RMS } ; search_tol = 0.5, { NEW }"
ZERO = f"fixed( 0, 1e-2 ) ; search_tol = 0.5, { NEW }"
CASES = { "bumps": "bosses", "filaments": "filaments", "pixels-clusters": "diracs en pixels", "diracs-clusters": "diracs, amas", "diracs-uniform": "diracs, uniformes" }


# ── the rows ──────────────────────────────────────────────────────────────────

def load( runs ):
    """`( case, n, seed, scheme ) -> row`, of the runs that ended"""
    rows = { }
    for f in sorted( ( Path( runs ) / HERE / "sweep.py" ).glob( "2026*/rows.json" ) ):
        for r in json.loads( f.read_text() ):
            if "seed" in r and r[ "n" ] != 300:
                rows[ r[ "case" ], r[ "n" ], r[ "seed" ], r[ "scheme" ] ] = r
    return rows


def cell( rows, case, n, seeds, scheme, what = "iters" ):
    """what the draws cost, `-` for one that did not converge"""
    got = [ rows.get( ( case, n, s, scheme ) ) for s in seeds ]
    if not any( got ):
        return ""
    return " · ".join( "<b class=bad>✗</b>" if not r[ "converged" ] else str( r[ what ] ) for r in got if r )


def table( pg, rows, n, seeds, schemes, cases ):
    cases = [ c for c in cases if any( ( c, n, s, k ) in rows for s in seeds for k in schemes.values() ) ]
    pg.table( [ "schéma", *( CASES[ c ] for c in cases ) ], [ [ name, *( cell( rows, c, n, seeds, k ) for c in cases ) ] for name, k in schemes.items() ] )


def curves( pg, rows, case, seed, schemes ):
    c = pg.chart( f"{ CASES[ case ] } ( tirage { seed } ) : masse mal placée", log = True, xlabel = "matrices" )
    for name, k in schemes.items():
        h = rows[ case, 1000, seed, k ][ "history" ]
        c.line( name ).set( numpy.arange( len( h ) ), numpy.maximum( [ i[ "err_l1" ] for i in h ], 1e-7 ) )


# ── the page ──────────────────────────────────────────────────────────────────

def build( rows ):
    pg = Page( ROOT / "rapports/matrice-etalee.view", "Second membre exact, matrice étalée : premiers essais", extra_css = ".bad{color:#f66}" )
    count = lambda cases, k, n = 1000, seeds = range( 10, 15 ): ( sum( rows[ c, n, s, k ][ "converged" ] for c in cases for s in seeds ), len( cases ) * len( seeds ) )
    images = [ "bumps", "filaments" ]
    med = lambda c, k, n = 1000, seeds = range( 10, 15 ): numpy.median( [ rows[ c, n, s, k ][ "iters" ] if rows[ c, n, s, k ][ "converged" ] else numpy.inf for s in seeds ] )
    fmt = lambda v: "✗" if numpy.isinf( v ) else f"{ v :.0f}"
    sure = lambda c, k: count( [ c ], k )[ 0 ]
    pg.brief( f"<b>Second membre exact et matrice modifiée : ça converge sans aucune continuation</b> sur les densités hétérogènes testées. Mais ce n'est pas surtout grâce à l'étalement : "
              f"l'essentiel vient du traitement des cellules qui disparaissent du diagramme. L'étalement est un petit plus, à condition de suivre la distance <b>moyenne</b> parcourue et non le max.<br>"
              f"5 tirages neufs, 1000 graines, matrices par résolution ( médiane ), sdot → nouveau : bosses { fmt( med( 'bumps', 'sdot' ) ) } → { fmt( med( 'bumps', CHOSEN ) ) }, "
              f"filaments { fmt( med( 'filaments', 'sdot' ) ) } → { fmt( med( 'filaments', CHOSEN ) ) } ( sdot échoue sur un des cinq ).<br>"
              f"<b>Diracs purs : pas encore robuste.</b> Affectation exacte sur { sure( 'diracs-uniform', CHOSEN ) } tirages sur 5 en uniforme, { sure( 'diracs-clusters', CHOSEN ) } sur 5 en amas ; les autres se coincent avec 0,6 à 1,6 % de masse mal placée.<br>"
              f"<b>À 4000 graines</b> : le gain reste d'un facteur 2 sur les filaments, il disparaît sur les bosses." )
    pg.fold( "Le schéma testé", "<p>On maximise le dual \\(\\Phi(w)\\), concave, de gradient \\(\\nu - a(w)\\), où \\(a\\) sont les masses des cellules pour la densité <b>exacte</b>. "
             "La direction est \\(d = M_\\sigma^{-1}(\\nu - a)\\), où \\(M_\\sigma\\) est la matrice de la densité étalée sur une largeur \\(\\sigma\\), plus un plancher de 1 % de la densité moyenne. "
             "\\(M_\\sigma\\) étant définie positive, \\(d\\) monte toujours, et le pas se règle sur la pente \\(\\Phi'(\\alpha) = \\langle \\nu - a(w+\\alpha d), d\\rangle\\), qui décroît.</p>"
             "<p>Une « matrice » = un assemblage et une résolution linéaire ; chaque essai de pas coûte en plus un diagramme. Arrêt : écart de masse sous 10⁻³ relatif dans chaque cellule. "
             "Pour les diracs, cela veut dire zéro écart, donc l'affectation exacte.</p>" )
    pg.fold( "Les cas", "<p>Graines uniformes dans le carré, masses égales, 2D.</p><ul><li><b>bosses</b> : quatre gaussiennes étroites, presque rien entre elles ;</li>"
             "<li><b>filaments</b> : un anneau et une droite de 3 pixels de large, un petit disque, zéro ailleurs ;</li><li><b>diracs</b> : autant de points que de graines, uniformes, ou deux amas et un anneau ;</li>"
             "<li><b>diracs en pixels</b> : les mêmes amas, chaque point étalé sur un pixel d'une grille 1024².</li></ul>" )

    pg.h2( "Résultat sur des tirages neufs" )
    pg.p( "J'ai choisi le réglage après une vingtaine d'essais sur trois tirages. Ce tableau est sur d'autres tirages : il ne doit rien à ce choix. Nombre de matrices par tirage, ✗ = pas convergé "
          "( sdot n'accepte pas de cible faite de diracs )." )
    main = { "sdot aujourd'hui": "sdot", "nouveau, largeur ∝ distance moyenne": CHOSEN, "nouveau, sans étalement": ZERO }
    pg.p( "<b>1000 graines</b>" ); table( pg, rows, 1000, range( 10, 15 ), main, CASES )
    pg.p( "<b>4000 graines</b>" ); table( pg, rows, 4000, range( 10, 12 ), main, CASES )
    cost = lambda c, k, n, seeds: numpy.median( [ rows[ c, n, s, k ][ "masses" ] for s in seeds ] )
    pg.p( "Diagrammes ( médiane, 1000 graines ; pour le nouveau schéma, ceux des essais de pas ) : " + " ; ".join(
          f"{ CASES[ c ] } { cost( c, 'sdot', 1000, range( 10, 15 ) ):.0f} → { cost( c, CHOSEN, 1000, range( 10, 15 ) ):.0f}" for c in images ) +
          ". Je ne compare pas les temps : le prototype est en Python, avec une factorisation directe." )

    pg.h2( "Ce qui compte, pièce par pièce" )
    pg.p( "Tirages 0, 1, 2 à 1000 graines ( un seul pour les pixels ), nombre de matrices." )
    old = f"{ NEW }"
    table( pg, rows, 1000, range( 3 ), {
        "sdot aujourd'hui"                                : "sdot",
        "échelle de flous classique, même Newton"         : "continuation ; lift = False, anchor = 0, keep = 0.1",
        "<b>pas optimal</b>, sans étalement"              : f"fixed( 0, 1e-2 ) ; { old }",
        "pas optimal, largeur fixe 0,02"                  : f"fixed( 0.02, 1e-2 ) ; { old }",
        "pas optimal, largeur ∝ distance max"             : f"travelled( 0.5, 0.5, 1e-2 ) ; { old }",
        "pas optimal, largeur ∝ distance moyenne"         : f"{ RMS } ; { old }",
        "pas optimal, distance restante connue ( oracle )": f"known( 0.2, 1e-2, quantile = 0.9 ) ; { old }",
        "<b>pas grossier</b>, sans étalement"             : ZERO,
        "pas grossier, largeur ∝ distance moyenne"        : CHOSEN,
        "pas presque libre ( 0,9 ), distance moyenne"     : f"{ RMS } ; search_tol = 0.9, { old }",
        "<b>sans réanimation</b> ( pas optimal, sans étalement )" : f"fixed( 0, 1e-2 ) ; lift = False, { old }",
        "<b>sans assise</b> ( idem )"                     : "fixed( 0, 1e-2 ) ; anchor = 0" }, CASES )
    pg.p( "<b>La géométrie d'abord.</b> Étaler la densité évite les cellules sans masse, pas les cellules qui <i>disparaissent</i> du diagramme. Si on interdit ces disparitions, le pas tombe vers 10⁻³ à 3·10⁻². "
          "Je les autorise donc, avec deux remèdes : la <b>réanimation</b> ( remonter le poids jusqu'à ce que la cellule retouche le support ; le dual monte aussi ) et "
          "l'<b>assise</b> ( ajouter à \\(M_\\sigma\\) le laplacien du diagramme de Voronoï uniforme, seulement autour des cellules écrasées )." )
    pg.p( "<b>L'étalement aide un peu, s'il reste petit.</b> Sur les tirages neufs, il fait gagner quelques matrices à 1000 graines et en perd quelques-unes à 4000 sur les filaments ; c'est sur les diracs uniformes qu'il sert le plus. Trop large, il dégrade beaucoup : M est alors fausse d'un facteur très variable d'un endroit à l'autre, et un seul α ne peut pas le rattraper. "
          "C'est ce qui disqualifie le max : quelques parois parties loin imposent leur largeur à tout le monde. Connaître la vraie distance restante n'apporte rien de net." )
    pg.p( "<b>Le pas optimal n'est pas le bon objectif.</b> On accepte dès que \\(|\\Phi'(\\alpha)| \\le 0{,}5\\,\\Phi'(0)\\) : deux à trois fois moins de diagrammes, et à peu près autant de matrices ou moins. Sur les diracs, \\(\\Phi\\) est affine par morceaux : "
          "le pas optimal tombe exactement sur un pli, et l'itération peut s'y coincer ( explication plausible, pas démontrée ). Accepter presque tout ( 0,9 ) casse les diracs." )
    pg.code( f"{ HERE }/rules.py", "def travelled", "return rule", note = "la largeur, filtre à oubli sur les distances parcourues", root = ROOT )
    curves( pg, rows, "filaments", 0, { "échelle de flous": "continuation ; lift = False, anchor = 0, keep = 0.1", "pas optimal, largeur max": f"travelled( 0.5, 0.5, 1e-2 ) ; { old }", "pas grossier, largeur moyenne": CHOSEN } )
    curves( pg, rows, "diracs-clusters", 0, { "pas optimal, largeur fixe 0,02": f"fixed( 0.02, 1e-2 ) ; { old }", "pas optimal, sans étalement": f"fixed( 0, 1e-2 ) ; { old }", "pas grossier, largeur moyenne": CHOSEN } )

    pg.h2( "Diracs contre diracs : finir avec un simplexe" )
    pg.p( "Même quand l'itération traîne, ses poids désignent vite les bonnes paires. Un simplexe creux, sur 16 candidats par point, finit alors avec la solution certifiée. Amas, 4000 points, un tirage :" )
    pg.table( [ "itérations avant", "temps ( prototype )", "simplexe", "tours" ], [ [ 0, "0 s", "21,2 s", 40 ], [ 10, "4,8 s", "2,4 s", 11 ], [ 20, "10,0 s", "1,2 s", 6 ], [ 40, "21,6 s", "0,6 s", 3 ], [ 80, "42,0 s", "0,4 s", 2 ] ] )
    pg.p( "À 1000 points, le simplexe seul, parti des plus proches voisins, suffit : moins d'une seconde. L'intérêt commence quand la cible est loin des graines et que n grandit." )

    pg.h2( "Ce qui n'est pas vérifié" )
    pg.p( "<ul><li>La montée en taille : rien au-delà de 4000 graines, et le gain sur les bosses s'y efface déjà. C'est le premier risque.</li><li>La 3D, les masses inégales, les graines concentrées.</li>"
          "<li>Les constantes ( facteur 1, oubli 0,5, plancher 1 %, assise 1, pas 0,5 ) sont peu réglées.</li><li>Le temps réel : il faut l'écrire dans le Newton C++ pour le connaître.</li>"
          "<li>L'essai d'hier ( plancher dans la matrice seule ) reste valable, mais il gardait la continuation et un pas réglé sur le résidu.</li></ul>" )
    pg.p( f"Code, non committé : { pg.source( HERE + '/newton.py', 'def solve', 'la boucle', ROOT ) }, { pg.source( HERE + '/rules.py', 'def travelled', 'les largeurs', ROOT ) }, "
          f"{ pg.source( HERE + '/line_search.py', 'def optimal_step', 'le pas', ROOT ) }, { pg.source( HERE + '/sweep.py', 'SCHEMES', 'la campagne', ROOT ) }." )
    pg.question( "Et ensuite ?", "<p>Je préfère comprendre la perte à 4000 avant de toucher au C++. Piste : partir d'une solution grossière ( moins de graines ), qui réduit la distance à parcourir sans flouter la cible.</p>", 0, choices = [
        "Comprendre la montée en taille ( 4 000 à 64 000 graines ), avec un départ multi-échelle en graines",
        "Porter dès maintenant le schéma dans le Newton C++, en option, pour mesurer de vrais temps",
        "Viser d'abord les diracs : quelques itérations puis simplexe, jusqu'à 1e5 points",
        "Rien, on s'arrête là" ] )
    pg.ask()
    pg.write()


if __name__ == "__main__":
    build( load( sys.argv[ 1 ] ) )
