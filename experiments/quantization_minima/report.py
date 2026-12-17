"""The page on the runs of `minima.py`, the last of each.    $( errand python --env jax ) report.py"""
import os, pickle, subprocess, sys
from pathlib import Path

HERE = Path( __file__ ).resolve().parent
sys.path[ :0 ] = [ str( HERE ), os.path.expanduser( "~/.claude/skills/page" ) ]
import numpy as np
from figures import draw_state
from page import Page

RUNS = Path( subprocess.check_output( [ "errand", "runs", "path" ], text = True, cwd = HERE ).strip() ) / "experiments/quantization_minima/minima.py"


def load( name ):
    run = sorted( f for f in ( RUNS / name ).iterdir() if f.name != "latest" and ( f / "results.pkl" ).exists() )[ -1 ]
    with open( run / "results.pkl", "rb" ) as f:
        return run, pickle.load( f )


def fr( v, digits = 1 ):
    return f"{ round( float( v ), digits ) + 0.0:.{ digits }f}".replace( ".", "," )


def span( rows, key, scale = 1, digits = 1 ):
    v = [ scale * r[ key ] for r in rows ]
    return f"{ fr( np.median( v ), digits ) } ({ fr( min( v ), digits ) } – { fr( max( v ), digits ) })"


def at( history, it ):
    """the last record at or before iteration `it`"""
    return [ h for h in history if h[ "it" ] <= it ][ -1 ]


runs = { k: load( k ) for k in ( "relax", "grain", "shake", "repel" ) }
relax = runs[ "relax" ][ 1 ]
pick = lambda **want: [ r for t, r in sorted( relax, key = lambda q: q[ 0 ][ "seed" ] ) if all( t[ k ] == v for k, v in want.items() ) ]
shaken = { ( t[ "kind" ], t[ "amplitude" ], t[ "seed" ] ): r for t, r in runs[ "shake" ][ 1 ] + runs[ "repel" ][ 1 ] }
grain = { ( t[ "radius" ], t[ "degrees" ] ): r for t, r in runs[ "grain" ][ 1 ] }
LEGEND = "Couleur : direction locale du réseau. Points rouges : moins de 6 voisins ; noirs : plus de 6."

pg = Page( HERE.parents[ 1 ] / "rapports/quantification-minima-locaux.view", "Les polycristaux de la quantification sont-ils des minima locaux ?" )

total, strict = len( relax ), sum( r[ "lowest" ] > 0 and r[ "saddles" ] >= 0 for _, r in relax )
clean = sum( r[ "defects" ] == 0 for _, r in relax )
pg.brief( f"""<b>Oui, presque toujours, pour W₂² avec une densité uniforme en 2D.</b> J'ai poussé { total } descentes depuis des points aléatoires
jusqu'à un gradient nul aux arrondis près, puis regardé la hessienne exacte : { strict } sur { total } finissent dans un minimum local strict, et seulement
{ clean } sans défaut, toutes à n = 252. Plus d'itérations n'y changent donc rien.<br>
<b>Mais ces minima sont peu profonds</b> : des secousses d'un tiers d'espacement autour des défauts, gardées quand l'énergie baisse, mènent 3 fois sur 3 à un
état presque monocristallin.<br>
<b>Ce qu'on voit dans otrec demande donc une autre explication</b> que « la descente finit par y arriver ». Je n'ai pas testé otrec lui-même.<br>
Oui, d'autres domaines se sont posé la question : grains des métaux, copolymères, colloïdes, et la quantification elle-même.""" )

pg.fold( "Ce qui est calculé", r"""<p>\(n\) diracs de masse égale sur un tore où le réseau hexagonal parfait tient exactement : pas de bord, et l'optimum est connu.
\(F(x) = W_2^2(\text{diracs}, \text{Lebesgue})\). Une itération de Lloyd, \(x \leftarrow b(x)\), est un pas de gradient.</p>
<ul><li><b>Défauts</b> : part des cellules qui n'ont pas 6 voisins.</li>
<li><b>Excès</b> : \(F / F_{\text{hexagone}} - 1\), en millièmes ; 0 pour le cristal parfait.</li>
<li><b>Secousse, déplacement</b> : en espacements entre voisins.</li></ul>
<p>Coût vérifié contre <code>sdot.plan</code> (12 chiffres), hessienne contre des différences finies (erreur relative 5e-10).</p>""", key = "quantif-minima-calcul" )

# ── the certificate ──────────────────────────────────────────────────────────
pg.h2( "1. Pousser les itérations : on s'arrête dans un vrai minimum" )
pg.p( "Itérer longtemps ne prouve rien : on peut toujours soupçonner une descente très lente. La hessienne tranche, et elle a une forme exacte, une somme sur les arêtes du diagramme :" )
pg.math( r"\delta^2\Phi = \sum_i 2 m_i |\delta x_i|^2 - \sum_{i \sim j} \int_{e_{ij}} \frac{(\delta c_i - \delta c_j)^2}{2\, d_{ij}}, \qquad c_i(y) = |y - x_i|^2 - \psi_i",
         "Les poids ψ sont ensuite éliminés (complément de Schur). Minimum strict : toutes les valeurs propres positives, aux deux translations près." )
NAMES = { "lloyd": "Lloyd", "nesterov": "Nesterov", "lbfgs": "L-BFGS" }
rows = [ ]
for side, method, equal in [ ( 32, m, e ) for e in ( True, False ) for m in NAMES ] + [ ( 16, "lbfgs", True ), ( 64, "lbfgs", True ) ]:
    r = pick( side = side, method = method, equal = equal )
    rows.append( [ NAMES[ method ], "égales" if equal else "libres (Voronoï)", r[ 0 ][ "n" ], len( r ), f"{ np.median( [ q[ 'iterations' ] for q in r ] ):.0f}", span( r, "defects", 100 ),
                   span( r, "excess", 1e3 ), f"{ sum( q[ 'lowest' ] > 0 for q in r ) } / { len( r ) }", f"{ sum( q[ 'defects' ] == 0 for q in r ) } / { len( r ) }" ] )
pg.table( [ "méthode", "masses", "n", "départs", "itérations (déplacement &lt; 1e-9)", "défauts, % : médiane (min – max)", "excès, ‰", "minimum strict", "sans défaut" ], rows )
pg.p( "À n = 252, une seule des 4 descentes sans défaut donne le cristal parfait ; les 3 autres donnent un monocristal légèrement déformé, parce que sa direction ne colle pas avec le tore.</p><p>Le Newton final ne rencontre aucun point selle. La plus petite valeur propre est du même ordre que celle du cristal parfait et divisée par 4 environ quand n est multiplié par 4 : le mode le plus mou est une onde élastique à l'échelle du domaine, pas un défaut prêt à céder." )

c = pg.chart( "Défauts au fil des itérations (n = 1020, médiane de 6 départs)", log = False, xlabel = "itération", ylabel = "défauts, %" )
for m, name in NAMES.items():
    r = pick( side = 32, method = m, equal = True )
    its = np.unique( np.geomspace( 5, max( q[ "iterations" ] for q in r ), 50 ).astype( int ) )
    its = its[ its <= 1500 ]
    c.line( name ).set( its, [ 100 * np.median( [ at( q[ "history" ], i )[ "defects" ] for q in r ] ) for i in its ] )
ll = pick( side = 32, method = "lloyd", equal = True )
med = lambda it: fr( 100 * np.median( [ at( q[ "history" ], it )[ "defects" ] for q in ll ] ) )
pg.p( f"<b>D'où l'impression que ça s'arrange toujours en itérant</b> : avec Lloyd, les défauts passent de { med( 100 ) } % à 100 itérations à { med( 1000 ) } % à 1000, puis { med( 20000 ) } % à l'arrêt complet. La baisse est réelle, mais elle s'arrête." )

big = pick( side = 64, method = "lbfgs", equal = True )[ 0 ]
draw_state( pg, f"n = { big[ 'n' ] }, minimum local certifié, { fr( 100 * big[ 'defects' ] ) } % de défauts", big[ "x" ], big[ "box" ], LEGEND )

# ── a grain ──────────────────────────────────────────────────────────────────
pg.h2( "2. Un grain tourné dans un cristal parfait : il disparaît ou il reste" )
radii, angles = sorted( { k[ 0 ] for k in grain } ), sorted( { k[ 1 ] for k in grain } )
cell = lambda r: "disparaît" if r[ "defects" ] == 0 else f"<b>reste</b> ({ fr( 100 * r[ 'defects' ] ) } %)"
pg.table( [ "rayon (espacements)", *( f"{ a }°" for a in angles ) ], [ [ str( r ).replace( ".", "," ), *( cell( grain[ r, a ] ) for a in angles ) ] for r in radii ] )
pg.p( "n = 1292, L-BFGS puis Newton ; entre parenthèses, les défauts restants. Les petits grains et ceux tournés de 3 à 6° guérissent seuls. Au-delà, le joint se bloque. « Reste » veut dire qu'il reste des défauts : le grain a pu rétrécir." )
a, b = grain[ 8, 10 ], grain[ 11, 30 ]
for title, r in ( ( "rayon 8, tourné de 10°", a ), ( "rayon 11, tourné de 30°", b ) ):
    draw_state( pg, title + " : départ", r[ "start" ], r[ "box" ], height = 320 )
    draw_state( pg, title + " : arrivée", r[ "x" ], r[ "box" ], LEGEND, height = 320 )

# ── out of it ────────────────────────────────────────────────────────────────
pg.h2( "3. En sortir : il faut une secousse, et de la bonne taille" )
pg.p( "Départ : l'état où L-BFGS s'arrête (n = 1020, 8,8 % de défauts, 3 graines). Chaque état final est de nouveau un minimum strict." )
KINDS = { "anneal": "recuit : 4000 Lloyd, bruit décroissant", "kicks": "secousses locales : 250 essais près des défauts, gardés si F baisse", "repel": "écarter chacun de son plus proche voisin, 60 fois" }
rows = [ ]
for kind, name in KINDS.items():
    for amp in sorted( { k[ 1 ] for k in shaken if k[ 0 ] == kind } ):
        r = [ shaken[ kind, amp, s ] for s in range( 3 ) ]
        rows.append( [ name, fr( amp, 2 ), span( r, "defects", 100 ), span( r, "excess", 1e3 ), span( r, "order", 1, 2 ) ] )
pg.table( [ "méthode", "amplitude", "défauts, %", "excès, ‰", "ordre global (1 = monocristal)" ], rows )
first = pick( side = 32, method = "lbfgs", equal = True )[ 0 ]
for title, r in ( ( "L-BFGS convergé", first ), ( "recuit, 0,10", shaken[ "anneal", 0.1, 0 ] ), ( "secousses locales, 0,35", shaken[ "kicks", 0.35, 0 ] ) ):
    draw_state( pg, title, r[ "x" ], r[ "box" ], LEGEND if r is not first else "", height = 360 )
pg.p( """<ul><li>À 0,1 espacement, 250 secousses locales ne trouvent presque jamais d'état plus bas. À 0,35, elles vident le domaine de ses joints.</li>
<li>Un bruit continu aide dès 0,05, est le meilleur vers 0,1, puis refond le cristal.</li>
<li>La troisième méthode est une version simplifiée de Gonzalez, Choksi et Nave : elle bouge tout le monde à la fois, sans chercher les défauts, en une soixantaine de relaxations.</li>
<li>Aucune n'a atteint le cristal parfait : il reste 0,4 à 0,8 % de défauts dans les meilleurs cas.</li></ul>""" )

# ── otrec ────────────────────────────────────────────────────────────────────
pg.h2( "4. Et otrec ?" )
pg.p( """Ton observation n'est pas contredite : otrec ne minimise pas cette énergie-là. Trois explications possibles, <b>aucune testée</b> :</p>
<ul><li><b>Le bruit des sous-ensembles de vues</b> : chaque paquet pousse les billes un peu différemment, comme le recuit ci-dessus.</li>
<li><b>Une autre énergie</b> : transport 1D par vue et billes de taille finie. Ses minima locaux peuvent être plus rares, ou ses vallées plus plates.</li>
<li><b>Une convergence lente prise pour la fin</b> : comme Lloyd de 100 à 1000 itérations. « Plus régulier » n'est pas encore « monocristallin » ; je n'ai pas trouvé de mesure de grains dans les rapports d'otrec.</li></ul>
<p>Un test départage les deux premières : L-BFGS sur toutes les vues (sans bruit) contre sous-ensembles, avec les mesures de grains d'ici.""" )

# ── literature ───────────────────────────────────────────────────────────────
pg.h2( "5. Qui s'est posé ces questions" )
L = lambda url, text: f"<a href='{ url }'>{ text }</a>"
pg.table( [ "domaine", "ce qu'on y trouve", "ce que j'ai lu" ], [
    [ "Quantification optimale", L( "https://arxiv.org/abs/1305.6540", "Bourne, Peletier, Roper" ) + " : énergie « extremely flat », le nombre de minima locaux stables augmente avec le nombre de cellules ; grains et joints même avec un algorithme génétique.", "passages de l'article" ],
    [ "", L( "https://arxiv.org/abs/2005.00094", "Gonzalez, Choksi, Nave" ) + " : les états de basse énergie ont des bassins minuscules, inaccessibles à une descente depuis un départ aléatoire. Alterne perturbation déterministe et Lloyd ; ils comparent l'effet à l'évolution des joints d'un polycristal.", "passages de l'article" ],
    [ "", "Lu, Sun, Pan, Wang 2012, « Global Optimization of CVT with Monte Carlo Approach » : perturber puis minimiser, idée reprise du repliement des protéines.", "résumé" ],
    [ "Maths de la cristallisation", L( "https://arxiv.org/abs/2012.12129", "Bourne, Cristoferi" ) + " : le réseau triangulaire est asymptotiquement optimal pour W₂. " + L( "https://arxiv.org/abs/2503.22680", "Tisdell, Choksi, Lu" ) + " : au plus O(n<sup>1/4</sup>) défauts pour l'optimum <i>global</i> sur le tore hexagonal. Ces résultats portent sur les minima globaux (ou leur voisinage), pas sur les minima locaux.", "théorèmes et résumés" ],
    [ "Dislocations", L( "https://cvgmt.sns.it/paper/2215/", "Alicandro, De Luca, Garroni, Ponsiglione" ) + " : de plus en plus de configurations métastables de singularités quand le pas du réseau diminue, sur réseau carré. Le bon mot-clé : <i>metastability, depinning</i>.", "résumé" ],
    [ "Grains des métaux", "Mouvement couplé des joints (Cahn, Taylor) : un grain rétrécit en tournant, ce sont tes « rotations locales ». " + L( "https://dept.math.lsa.umich.edu/~esedoglu/Papers_Preprints/grainrotation.pdf", "un modèle de rotation de grains" ) + ".", "extraits" ],
    [ "Cristaux par champ de phase", L( "https://arxiv.org/abs/1305.6063", "Bjerre et al." ) + " : la croissance des grains stagne pour une trempe profonde, et continue près de la fusion.", "résumé" ],
    [ "Copolymères à blocs", L( "https://collaborate.princeton.edu/en/publications/pattern-coarsening-in-a-2d-hexagonal-system/", "Harrison et al." ) + " : le même motif hexagonal 2D, en vrai, qui grossit grain par grain. Sur les motifs en bandes du même groupe, l'ordre croît très lentement (exposant proche de 1/4) ; ils alignent les films par cisaillement.", "résumés" ],
] )
pg.p( "Le vocabulaire utile pour chercher : <i>inherent structures</i> (minima atteints par trempe), <i>grain boundary pinning</i>, <i>basin hopping</i>, <i>activation-relaxation</i>." )

pg.h2( "Pas fait" )
pg.p( """<ul><li>Densité non uniforme, bords, 3D : rien. Une densité variable impose des défauts même à l'optimum.</li>
<li>Barrières d'énergie non calculées : leur taille est seulement suggérée par l'amplitude des secousses.</li>
<li>3 graines pour les secousses, 3 départs à n = 4080 ; un seul jeu de réglages par méthode (nombre d'étapes, durée du recuit).</li>
<li>Rien n'est ajouté à <code>sdot.quantization</code>, rien n'est commité.</li></ul>""" )
pg.p( "Code : " + pg.source( str( HERE / "lattice/energy.py" ), "def _second_variation", "la hessienne" ) + ", " + pg.source( str( HERE / "tasks.py" ), "def kicked", "les secousses" ) + ". Runs : " + ", ".join( pg.run_link( run, k ) for k, ( run, _ ) in runs.items() ) + "." )

pg.question( "Et ensuite ?", "<p>Je préfère otrec d'abord : c'est de là que vient ton intuition, et c'est le seul point où ce que je mesure et ce que tu observes ne se rejoignent pas encore.</p>", 0, choices = [
    "Mesurer les grains dans otrec : L-BFGS sur toutes les vues contre sous-ensembles",
    "Ajouter une option de secousses à sdot.quantization",
    "Calculer les barrières : le chemin et l'énergie pour qu'un grain disparaisse",
    "Refaire avec une densité non uniforme, puis en 3D",
    "Rien, on s'arrête là" ] )
pg.ask()
pg.write()
print( pg.out )
