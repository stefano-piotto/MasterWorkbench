# Local docking targets

Copy receptor `.pdb` or `.pdbqt` files anywhere below this directory and the
Docking page will list them automatically. Files uploaded through the web app
are stored in one subdirectory per target together with a JSON manifest that
keeps the display name and Vina search-box coordinates.

AutoDock Vina consumes prepared `.pdbqt` receptors. A `.pdb` file can be
registered and inspected here, but it must be parameterized before a docking
run.
