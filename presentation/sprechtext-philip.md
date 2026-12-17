# Sprechtext Philip: Folien 6, 7 und 12

## Folie 6

Mit dem bisherigen Ansatz konnten wir 19 Kameraposen nicht bestimmen. Dafür nehmen wir zusätzlich COLMAP. COLMAP ist ein Programm, welches visuell markante Stellen in mehreren Bildern findet und einander zuordnet. Damit lassen sich alle 57 Kameraposen bestimmen. Allerdings haben wir nun zwei Probleme: Zum einen weiss COLMAP nicht, wo oben ist, und andererseits kennt das Koordinatensystem von COLMAP keinen Massstab. Daher kombinieren wir den Ansatz von vorhin und COLMAP, indem wir mittels einer Ähnlichkeitstransformation die beiden Koordinatensysteme kombinieren. Dies erreichen wir mittels Umeyama, welches uns 7 Zahlen liefert: 3 für die Rotation, 3 für die Translation und eine letzte für den Massstab.

## Folie 7

Nun haben wir 57 Posen in einem Millimeter-Koordinatensystem und müssen bestimmen, welche Pixel zum Brötchen gehören und welche zum Hintergrund. Dafür verwenden wir GrabCut. Anstatt eine Box drumherum zu zeichnen, wissen wir, dass die Marker und der weisse Bildschirm zum Hintergrund gehören, und starten daher in der Mitte, wo wir sicher sind, dass es zum Brötchen gehört. Jetzt bauen wir einen Block aus 1-mm-Voxeln auf und berechnen für jeden Voxel, ob er auf mindestens 3 Bildern auf dem Hintergrund landet. Wenn ja, verwerfen wir den Voxel. Übrig bleibt nun die Visual Hull des Brötchens.

## Folie 12

Das ist das Ergebnis: ein 3D-Brötchen, gerendert mit unserem eigenen Rasterisierer. Der Hintergrund ist leer, weil wir nur innerhalb der Masken trainiert haben. Das Modell besteht nur aus Brötli.

## Folie 13

Zum Schluss unsere Reflexion: Die grössten Fehler entstehen bei der Aufnahme, nicht im Code. Unser Code liegt nur 0,12 dB hinter gsplat. Was uns Punkte kostet, sind die Fotos.

Erstens die Belichtung: Zwei Testfotos sind 10 bis 15 % dunkler, weil wir die Belichtung nicht fixiert haben. Dort verlieren beide Modelle 5 bis 8 dB.

Zweitens: bei hellem Licht kalibrieren. Dann gibt es mehr scharfe Ansichten und eine genauere Brennweite.

Drittens: Das Objekt muss kleiner sein als die freie Mitte. Dann sieht jedes Foto genug Marker, und wir brauchen COLMAP nicht mehr.

Viertens: in der Zielauflösung trainieren. Sonst zerfällt das Modell beim Hineinzoomen.

Rechts sieht man, warum wir maskiert trainiert haben: Ein Modell aus ganzen Bildern stimmt nur von dort, wo fotografiert wurde. Von aussen besteht der Hintergrund nur aus Flecken.
