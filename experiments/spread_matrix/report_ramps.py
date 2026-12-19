"""The page of the seventh round ( 2026-12-18 ): the ramps of sdot on the target, the step judged on the target plus a floor, and what
limits that step -- runs `hold-ramps` of `campaign_hold.py ramps` on lmo and a trace on the Mac, copied here."""

from report import ROOT, Page

pg = Page( ROOT / "rapports/matrice-etalee-7.view", "Les rampes, le pas sur l'intégrale avec plancher, et les cellules trop pleines" )
pg.brief( "<b>Les rampes ne sont pas la cause</b> : avec la cible sans sauts ( interpolée P1 entre les centres de pixel ), les bosses et les filaments à 3e4 échouent pareil ( erreur 16 à 40 ), et la mixte à 1e4, qui passait, échoue.<br>"
          "<b>Le pas jugé sur l'intégrale avec plancher</b> ( ta remarque ) : aucune résolution ne converge, même avec un plancher de 100 fois la moyenne ( presque l'aire ). Il n'y a plus de cellule vidée, mais le pas tombe à ~1e-2 et chaque matrice coûte ~46 balayages.<br>"
          "<b>Ce que ça m'a montré</b> : les cellules qui arrêtent le pas sont des cellules <b>trop pleines</b>, posées sur le cœur d'une bosse ( 100 fois leur cible ). La direction les fait reculer si fort qu'elles se vident entièrement dès t ≈ 0.03 au lieu de redescendre à leur cible. C'est sans doute la source des cellules qui se vident en boucle." )
pg.fold( "Rappel : le schéma", "<p>Direction \\(d = M_\\sigma^{-1}(\\nu - a)\\) : \\(a\\) de la densité <b>exacte</b>, \\(M_\\sigma\\) de la densité floutée + plancher, plus le laplacien de Voronoï sur les murs des cellules écrasées. "
         "Pas accepté quand la pente du dual a perdu la moitié. Une cellule sans géométrie est relevée jusqu'à toucher le support ( un centre de pixel où la cible dépasse 1e-3 fois la moyenne ).</p>", key = "schema" )
pg.fold( "Rappel : les rampes de sdot", "<p>Une image est constante par pixel : la masse d'une cellule saute de pente chaque fois qu'un de ses murs passe un bord de pixel, et le modèle linéaire de Newton se trompe dès que les cellules bougent de plus d'un pixel ( ce que sdot appelle la « surprise » ). "
         "Les <b>rampes</b> remplacent chaque saut par une rampe linéaire de demi-largeur \\(\\varepsilon\\) à cheval sur le bord ( " + "<code>Convolved::at( s, eps )</code>, <code>Solve.h</code> ) ; \\(\\varepsilon = p/2\\) est l'interpolation P1 des centres de pixel. "
         "Quand sdot est surpris, il résout d'abord avec des rampes ( et un flou si le chemin dépasse un pixel ), puis resserre \\(\\varepsilon\\) jusqu'à l'image elle-même.</p>", key = "rampes" )

pg.h2( "Les rampes" )
pg.p( "Testé en remplaçant la cible par la cible à rampes pour le second membre et les essais de pas ( option <code>ramp</code>, en pixels ; 0.5 = P1 ). L'erreur finale est mesurée sur la cible exacte ; « résolu » veut dire que le problème à rampes a convergé." )
pg.table( [ "cas", "sans rampes", "rampes 0.5 px ( P1 )", "rampes 0.25 px" ], [
    [ "bosses 1000", "26 · 27", "25 · 29 résolu ( erreur exacte 1e-2 )", "25 · 29 résolu ( 4e-3 )" ],
    [ "bosses 1e4", "121 · 127", "131 · 152 résolu ( 5e-2 )", "168 · 108 résolu ( 2e-2 )" ],
    [ "bosses 3e4", "✗ ( 18 )", "✗ ( 16 )", "✗ ( 19 )" ],
    [ "filaments 3e4", "✗ ( 29 )", "✗ ( 40 )", "✗ ( 21 )" ],
    [ "mixte 1e4", "114", "✗ ( 1.0 )", "—" ] ] )
pg.p( "Sans sauts, le blocage à 3e4 reste entier : l'hypothèse tombe. Ce qui distinguait 512² ( échoue ) de 2048² ( passe ) n'est donc pas la régularité de la densité." )

pg.h2( "Le pas jugé sur l'intégrale avec plancher" )
pg.p( "Ce que j'ai codé ( " + pg.source( "src/sdot/include/sdot/sdotplan/spread/SpreadNewton.h", "set_floor" ) + " ) : la masse de chaque cellule dans la densité <i>exacte + c × moyenne</i>, mesurée à t = 0 et à chaque essai ( un balayage de plus par essai ). "
      "Un pas est refusé si une cellule y tombe sous <code>keep × min( masse à 0, ν )</code> ; on recule au croisement estimé et on prend le premier pas qui respecte le plancher." )
pg.table( [ "bosses 1000 ( 300 matrices max )", "graine 0", "graine 1" ], [
    [ "sans plancher", "26 matrices, 95 balayages", "27 matrices, 96 balayages" ],
    [ "keep 0.1, c = 1 ( Mac, 150 max )", "✗ erreur 13.5, 6416 balayages", "✗ erreur 10.4" ],
    [ "keep 0.1, c = 10", "✗ erreur 12, 13 918 balayages", "✗ erreur 7.8" ],
    [ "keep 0.1, c = 100", "✗ erreur 13, 14 409 balayages", "✗ erreur 8.1" ],
    [ "keep 0.01, c = 100", "✗ erreur 12, 14 707 balayages", "✗ erreur 6.8" ] ] )
pg.p( "Plus aucune cellule ne se vide ( 0 relevée ), mais le pas reste vers 1e-2 et le résidu descend à peine. Même l'aire seule ( c = 100 ) ne laisse pas passer : ce sont donc les cellules elles-mêmes qui disparaissent, pas seulement leur masse." )

pg.h2( "Qui arrête le pas : les cellules trop pleines" )
pg.p( "Trace des essais refusés, bosses 1000, première itération ( c = 1 ) : la cellule qui croise le plancher le plus tôt." )
pg.table( [ "essai t", "cellules sous le plancher", "la première : masse à 0", "à t", "cible ν", "\\(d_i\\)" ], [
    [ "1", "383", "6.5e-6", "0", "1e-3", "+4.2e-2" ], [ "0.25", "97", "5.8e-8", "0", "1e-3", "−4.6e-4" ],
    [ "0.125", "35", "2.6e-2", "0", "1e-3", "−0.136" ], [ "0.0625", "11", "0.124", "0", "1e-3", "−0.125" ],
    [ "0.031", "3", "0.124", "0", "1e-3", "−0.125" ], [ "0.016", "1", "0.124", "0", "1e-3", "−0.125" ] ] )
pg.p( "Aux grands pas, ce sont des miettes ( les cellules presque vides, qui sont libres de partir ). Aux petits pas, ce sont toujours des cellules qui tiennent <b>100 fois leur cible</b> : posées au cœur d'une bosse, la direction les fait reculer si fort qu'elles perdent tout, au lieu de s'arrêter à ν. "
      "Mon explication : la matrice voit la densité <i>floutée</i>, bien plus basse que la vraie au sommet d'une bosse étroite. Elle croit qu'il faut beaucoup reculer pour perdre la masse en trop, alors que la vraie densité la fait perdre ~100 fois plus vite. "
      "Ce n'est pas vérifié au-delà de cette trace ( pas compté à 3e4 ), mais c'est cohérent avec la page 5 : les cellules relevées visent les points les plus denses, et y sont chassées de nouveau." )

pg.question( "Et ensuite ?", "Si c'est la sous-estimation de la densité sous les cellules trop pleines, le remède est dans la matrice, pas dans le pas : une densité de matrice qui ne descend jamais sous la vraie, par exemple <i>max( exacte, floutée + plancher )</i>. "
             "Elle reste positive partout ( le flou et le plancher ) et voit les sommets des bosses ; elle coûte le même balayage. "
             "Je commencerais par compter, à 3e4, combien des cellules vidées étaient trop pleines juste avant, pour confirmer, puis l'essai sur bosses 1e3 à 3e4 et la mixte.",
             0, [ "Vérifier à 3e4, puis la matrice sur max( exacte, floutée + plancher )", "Directement la matrice sur max( exacte, floutée + plancher )", "Laisser les bosses à sdot : mesurer mixte et pixels à 1e5 contre sdot", "Rien, on s'arrête là" ] )
pg.ask()
pg.write()
