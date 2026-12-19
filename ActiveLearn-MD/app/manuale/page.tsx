const sections = [
  {
    title: "Struttura",
    items: [
      "Ogni progetto del master entra come modulo selezionabile nella rail superiore.",
      "La sidebar conserva runtime, percorsi, storage e pulizia globale.",
      "Le tab centrali raccolgono i blocchi operativi del notebook o della pipeline.",
    ],
  },
  {
    title: "ActiveLearn-MD",
    items: [
      "Block 1 copre dipendenze, diagnostica, configurazione e creazione cartelle.",
      "I blocchi successivi caricano molecole, applicano QC e producono descrittori.",
      "Il test SMILES anticipa il widget molecolare presente nel notebook.",
    ],
  },
  {
    title: "Estensione",
    items: [
      "I prossimi quattro progetti possono riusare header, tab, sidebar e tabelle.",
      "Ogni modulo potra avere adapter dedicati per docking, FEP, MD, QM o assay.",
      "Risultati e metriche restano leggibili in componenti compatti e ripetibili.",
    ],
  },
];

export default function Manuale() {
  return (
    <main className="manual-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Torna al Workbench">
          <span className="brand-mark">MW</span>
          <span>
            <strong>Master Workbench</strong>
            <small>Manuale operativo</small>
          </span>
        </a>
        <nav className="nav-links" aria-label="Manual navigation">
          <a href="/">Workbench</a>
          <a href="/#projects">Projects</a>
          <a href="/#workspace">Workspace</a>
        </nav>
      </header>

      <section className="manual-hero">
        <p className="section-kicker">Reference</p>
        <h1>Manuale del Workbench</h1>
        <p>
          Guida compatta alla struttura usata per integrare ActiveLearn-MD e i prossimi quattro progetti del master.
        </p>
      </section>

      <section className="manual-grid" aria-label="Manual sections">
        {sections.map((section) => (
          <article className="manual-section" key={section.title}>
            <h2>{section.title}</h2>
            <ul>
              {section.items.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </article>
        ))}
      </section>
    </main>
  );
}
