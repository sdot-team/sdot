"""The page of the second round ( the mixed target, the log residual, the penalty of the high frequencies ), from the rows of every run:
`python report_penalty.py RUNS_DIR`"""

import sys

import matplotlib
matplotlib.use( "Agg" )
import matplotlib.pyplot as plt
import numpy

import report
from cases import mixed
from report import HERE, ROOT, Page, cell, load

WANT = "travelled( 1, 0.5, 1e-2, norm = 'want_rms' ) ; search_tol = 0.5"
WALK = "travelled( 1, 0.5, 1e-2, norm = 'walk_rms' ) ; search_tol = 0.5"
HF = f"{ WANT }, stabilizer = high_frequencies( 3 )"
BOTH = f"{ WANT }, stabilizer = both( crushed(), high_frequencies( 1 ) )"
CASES = { "mixed": "mixte", "pixels-clusters": "diracs en pixels, amas", "bumps": "bosses", "filaments": "filaments", "diracs-clusters": "diracs purs, amas", "diracs-uniform": "diracs purs, uniformes" }


def table( pg, rows, n, draws, schemes, cases ):
    """`draws`: case -> its draws"""
    pg.table( [ "schéma", *( CASES[ c ] for c in cases ) ], [ [ name, *( cell( rows, c, n, draws[ c ], k ) for c in cases ) ] for name, k in schemes.items() ] )


def target_figure():
    grid = mixed( 1000, numpy.random.default_rng( 20 ), 1024 ).reshape( 256, 4, 256, 4 ).max( ( 1, 3 ) )
    fig, ax = plt.subplots( figsize = ( 3.6, 3.6 ) )
    ax.imshow( grid.T > 0, origin = "lower", cmap = "gray", extent = ( 0, 1, 0, 1 ) ); ax.axis( "off" )
    return fig


def build( rows ):
    pg = Page( ROOT / "rapports/matrice-etalee-2.view", "Cible mixte, log du résidu, hautes fréquences", extra_css = ".bad{color:#f66}" )
    fresh = { c: range( 20, 25 ) for c in CASES }
    pg.brief( "<b>Ta pénalisation des hautes fréquences marche</b>, et le schéma passe le test de robustesse que tu proposes : une cible faite de diracs, de lignes et d'une zone plate. "
              "Sur 5 tirages neufs à 1000 graines et 2 à 4000, il converge à chaque fois ( 69 à 78 matrices, puis 86 et 106 ) ; sdot échoue à chaque fois. Aucune continuation, pas de simplexe.<br>"
              "<b>Le log</b> aide quand rien d'autre ne tient les cellules écrasées ; avec la pénalisation ou l'assise, il n'apporte rien.<br>"
              "<b>Reste ouvert</b> : les diracs <i>ponctuels</i> en amas, 2 tirages sur 5. Les mêmes amas avec des diracs d'un pixel passent 5 fois sur 5." )
    pg.fold( "Rappel : le schéma", "<p>Direction \\(d = (M_\\sigma + P)^{-1}(\\nu - a)\\) : \\(a\\) vient de la densité <b>exacte</b>, \\(M_\\sigma\\) de la densité étalée sur \\(\\sigma\\) avec un plancher de 1 %. "
             "Le pas est accepté dès que la pente du dual est tombée de moitié. Les cellules peuvent disparaître : leur poids est alors remonté jusqu'à ce qu'elles retouchent le support ( <b>réanimation</b> ).</p>"
             "<p>Une matrice = un assemblage et une résolution linéaire. Arrêt : 10⁻³ relatif dans chaque cellule ( sdot : même seuil ).</p>" )

    pg.h2( "La cible mixte" )
    pg.figure( target_figure(), "cible.png", "Un tiers de la masse dans le rectangle, un tiers dans l'anneau et la droite ( 3 pixels de large ), un tiers dans 333 diracs d'un pixel. Zéro ailleurs. Grille 1024²." )

    pg.h2( "Résultat sur des tirages neufs" )
    pg.p( "Matrices par tirage, ✗ = pas convergé ( arrêt à 300 ; sdot est allé jusqu'à 600 ). Aucun réglage n'a été fait sur ces tirages." )
    main = { "sdot aujourd'hui": "sdot", "<b>hautes fréquences</b>": HF, "assise locale ( page précédente )": WANT, "les deux": BOTH, "hautes fréquences, sans réanimation": f"{ HF }, lift = False" }
    pg.p( "<b>1000 graines</b>" ); table( pg, rows, 1000, fresh, main, CASES )
    few = { c: range( 20, 22 ) for c in CASES }
    pg.p( "<b>4000 graines</b>" ); table( pg, rows, 4000, few, dict( list( main.items() )[ :4 ] ), [ "mixed", "pixels-clusters", "bumps", "filaments" ] )
    pg.p( "Les trois variantes se valent à peu près ; l'assise locale est un peu devant sur la cible mixte. Je préfère quand même les hautes fréquences : un seul terme, partout, sans seuil pour décider qu'une cellule est « écrasée ». "
          "Sur les bosses, rien de gagné sur sdot à 4000 graines. La réanimation reste utile : sans elle, deux à quatre fois plus de matrices sur les bosses et les filaments." )

    pg.h2( "La pénalisation des hautes fréquences" )
    pg.math( r"P = \mu\,\epsilon\; L\,D^{-1}L, \qquad \epsilon = \tfrac12\sum_i |a_i-\nu_i|", "L : laplacien d'une densité constante sur le diagramme de Voronoï des graines, D sa diagonale" )
    pg.p( "Un cran au-dessus de ce que tu suggérais : une densité constante donne \\(L\\), qui freine tous les déplacements ; \\(L D^{-1} L\\) freine les écarts entre voisins et presque pas les grands mouvements d'ensemble. "
          "Le facteur \\(\\epsilon\\), la part de masse mal placée, l'efface à l'arrivée. Tirages de réglage, matrices ( ici, ✗ = pas convergé en 150 ) :" )
    tune = { "mixed": range( 2 ), "pixels-clusters": range( 2 ), "bumps": range( 2 ), "filaments": range( 2 ), "diracs-clusters": range( 10, 13 ) }
    table( pg, rows, 1000, tune, { **{ f"hautes fréquences, μ = { m }": f"{ WANT }, stabilizer = high_frequencies( { m } )" for m in ( 1, 3, 10, 30 ) },
                                   "densité constante, μ = 3": f"{ WANT }, stabilizer = uniform( 3 )",
                                   "( largeur sur la distance parcourue ) μ = 0,01": f"{ WALK }, stabilizer = high_frequencies( 0.01 )",
                                   "( idem ) μ = 0,1": f"{ WALK }, stabilizer = high_frequencies( 0.1 )",
                                   "( idem ) μ = 1": f"{ WALK }, stabilizer = high_frequencies( 1 )" }, tune )
    pg.p( "Le dosage est peu sensible entre 1 et 10. La densité constante marche aussi." )
    pg.code( f"{ HERE }/stabilizers.py", "def high_frequencies", "return add", root = ROOT )

    pg.h2( "Le log du résidu" )
    pg.p( "Avec deux densités, « écrasée » peut se lire dans l'une ou l'autre. J'ai testé la formule de sdot ( sur la densité exacte ) et une version qui lit le remplissage dans la densité étalée. Un seul tirage :" )
    one = { "mixed": range( 1 ), "bumps": range( 1 ) }
    W = "travelled(1,.5,1e-2,norm='walk_rms') ; search_tol=.5"
    table( pg, rows, 1000, one, { "rien pour tenir les cellules": f"{ W }, stabilizer=none()", "log ( densité étalée ) seul": f"{ W }, residual='log-spread', stabilizer=none()", "assise seule": W,
                                  "assise + log ( densité étalée )": f"{ W }, residual='log-spread'", "assise + log ( densité exacte )": f"{ W }, residual='log'" }, one )
    pg.p( "Ton argument se vérifie sur les bosses : sans rien d'autre, le log fait passer de 144 à 87. Mais la pénalisation traite le même mal plus efficacement, et les deux ensemble se gênent : le log freine aussi des cellules qui auraient pu bouger. "
          "Dans son cadre habituel, où aucune cellule n'a le droit de disparaître, rien ne converge en 150 matrices avec un second membre exact, log ou pas. Cela ne remet pas en cause le log dans sdot, qui n'a pas le même second membre." )

    pg.h2( "Et quand les diracs deviennent plus fins ?" )
    sizes, its = [ ], [ ]
    for size, name in ( ( 256, "mixed@256" ), ( 512, "mixed@512" ), ( 1024, "mixed" ), ( 2048, "mixed@2048" ) ):
        for s in range( 20, 25 ):
            r = rows.get( ( name, 1000, s, HF ) )
            if r and r[ "converged" ]:
                sizes.append( size ); its.append( r[ "iters" ] )
    c = pg.chart( "Cible mixte, 1000 graines", xlog = True, xlabel = "pixels par côté ( un dirac = un pixel )", ylabel = "matrices" )
    c.points( "un tirage" ).set( sizes, its )
    pg.p( "Environ 20 matrices de plus à chaque fois que le pixel est divisé par deux : la croissance ressemble à un logarithme de la finesse. Les lignes s'affinent en même temps ( toujours 3 pixels ). "
          "Un seul tirage à 2048² : j'ai arrêté le second, trop long ( c'est sdot, lancé pour comparaison, qui prenait le temps )." )
    pg.p( "Cela cadre avec l'échec sur les diracs <i>ponctuels</i> : dès qu'ils ont une épaisseur, même de 1/30 d'espacement entre graines, la masse d'une cellule varie continûment et l'itération aboutit. Sans épaisseur, le dual est affine par morceaux, et elle se coince sur un pli avec 0,4 à 4 % de masse mal placée. "
          "Pour une cible mixte à vrais diracs, il faudra de toute façon une règle : à l'optimum, un dirac peut devoir être partagé entre plusieurs cellules." )

    pg.h2( "Ce qui n'est pas vérifié" )
    pg.p( "<ul><li>Au-delà de 4000 graines, en 3D, avec des masses inégales.</li><li>Le temps réel : prototype Python, factorisation directe. \\(L D^{-1} L\\) a un voisinage plus large que M, donc le multigrille de sdot devra être adapté ou remplacé par un gradient conjugué qui n'assemble pas P.</li>"
          "<li>Une matrice demande ici 2 à 5 essais de pas, chacun un diagramme. C'est là que servirait ton idée d'éviter de refaire les diagrammes.</li></ul>" )
    pg.p( f"Code, non committé : { pg.source( HERE + '/stabilizers.py', 'def high_frequencies', 'la pénalisation', ROOT ) }, { pg.source( HERE + '/residual.py', 'def log_spread', 'le log', ROOT ) }, "
          f"{ pg.source( HERE + '/newton.py', 'def solve', 'la boucle', ROOT ) }, { pg.source( HERE + '/validate_penalty.sh', 1, 'la validation', ROOT ) }." )
    pg.question( "Les vrais diracs", "<p>Donner une épaisseur minuscule revient à choisir une précision : le dirac est étalé sur τ, petit devant l'espacement des graines. L'autre voie garde des points et accepte qu'un dirac soit partagé entre cellules, ce qui demande un autre critère d'arrêt.</p>", 0, choices = [
        "Un dirac = une petite tache de largeur τ, choisie par la tolérance", "Garder des points et gérer le partage d'un dirac entre cellules" ] )
    pg.question( "Et ensuite ?", "<p>Le test de robustesse est passé en petit. Le risque qui reste est la taille, et il se mesure mieux dans le vrai solveur que dans le prototype.</p>", 0, choices = [
        "Porter le schéma dans le Newton C++ en option ( CPU, 2D ) et mesurer jusqu'à 1e5 graines",
        "Rester au prototype et monter d'abord à 16 000 et 64 000 graines",
        "Réduire d'abord le nombre de diagrammes par essai de pas",
        "Rien, on s'arrête là" ] )
    pg.ask()
    pg.write()


if __name__ == "__main__":
    build( load( sys.argv[ 1 ] ) )
