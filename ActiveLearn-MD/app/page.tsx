"use client";

import { useMemo, useState } from "react";

type TabKey = "overview" | "diagnostics" | "configuration" | "data" | "features" | "smiles";

const projects = [
  {
    id: "activelearn",
    name: "ActiveLearn-MD",
    status: "Ready",
    focus: "Active learning for molecule and evaluation selection",
    accent: "active",
  },
  {
    id: "project-2",
    name: "Master Project 2",
    status: "Slot",
    focus: "Reserved for the next workflow",
    accent: "idle",
  },
  {
    id: "project-3",
    name: "Master Project 3",
    status: "Slot",
    focus: "Reserved for the next workflow",
    accent: "idle",
  },
  {
    id: "project-4",
    name: "Master Project 4",
    status: "Slot",
    focus: "Reserved for the next workflow",
    accent: "idle",
  },
  {
    id: "project-5",
    name: "Master Project 5",
    status: "Slot",
    focus: "Reserved for the next workflow",
    accent: "idle",
  },
];

const tabs: { key: TabKey; label: string }[] = [
  { key: "overview", label: "Workflow" },
  { key: "diagnostics", label: "Diagnostics" },
  { key: "configuration", label: "Configuration" },
  { key: "data", label: "Data intake" },
  { key: "features", label: "Features" },
  { key: "smiles", label: "SMILES test" },
];

const diagnostics = [
  ["Python", "3.12.13", "ok"],
  ["RDKit", "2026.03.5", "ok"],
  ["scikit-learn", "1.6.1", "ok"],
  ["pandas", "validated import", "ok"],
  ["Molecule parser", "SMILES roundtrip", "ok"],
];

const configRows = [
  ["project.name", "ActiveLearn-MD"],
  ["task_name", "docking_model_improvement"],
  ["selection_mode", "model_improvement"],
  ["primary_output", "docking_score"],
  ["morgan_radius", "2"],
  ["morgan_bits", "2048"],
];

const datasets = [
  ["evaluated_molecules.csv", "evaluated", "QC + known targets", "ready"],
  ["candidate_molecules.csv", "candidate", "QC + novelty filters", "ready"],
  ["feature_matrix.parquet", "derived", "Morgan + RDKit descriptors", "planned"],
];

const descriptors = [
  "MolWt",
  "LogP",
  "TPSA",
  "HBD",
  "HBA",
  "RotBonds",
  "RingCount",
  "MorganCounts",
  "MorganBits",
];

export default function Home() {
  const [activeTab, setActiveTab] = useState<TabKey>("overview");
  const [selectedProject, setSelectedProject] = useState("activelearn");
  const [smiles, setSmiles] = useState("CCOC(=O)C");

  const project = useMemo(
    () => projects.find((item) => item.id === selectedProject) ?? projects[0],
    [selectedProject],
  );

  const quickScore = useMemo(() => {
    const atoms = smiles.replace(/[^A-ZcnopsBrCl]/g, "").length;
    const complexity = Math.min(99, Math.max(8, atoms * 7));
    const uncertainty = Math.min(0.94, 0.18 + atoms * 0.035);
    return {
      atoms,
      complexity,
      uncertainty: uncertainty.toFixed(2),
    };
  }, [smiles]);

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Master Workbench home">
          <span className="brand-mark">MW</span>
          <span>
            <strong>Master Workbench</strong>
            <small>Scientific project hub</small>
          </span>
        </a>
        <nav className="nav-links" aria-label="Primary navigation">
          <a href="#projects">Projects</a>
          <a href="#workspace">Workspace</a>
          <a href="/manuale">Manuale</a>
        </nav>
      </header>

      <section className="intro-band" aria-labelledby="page-title">
        <div>
          <p className="section-kicker">TAU-Vina visual language</p>
          <h1 id="page-title">Workbench operativo per i 5 progetti del master</h1>
          <p>
            Console compatta per far confluire notebook, configurazioni, runtime e risultati in un unico ambiente.
            Il primo modulo importato e ActiveLearn-MD.
          </p>
        </div>
        <div className="run-strip" aria-label="Active runtime status">
          <span>Runtime</span>
          <strong>Colab / Local</strong>
          <span>Mode</span>
          <strong>model_improvement</strong>
        </div>
      </section>

      <section id="projects" className="project-rail" aria-label="Master projects">
        {projects.map((item) => (
          <button
            className={`project-tile ${selectedProject === item.id ? "selected" : ""}`}
            key={item.id}
            onClick={() => setSelectedProject(item.id)}
            type="button"
          >
            <span className={`project-status ${item.accent}`}>{item.status}</span>
            <strong>{item.name}</strong>
            <small>{item.focus}</small>
          </button>
        ))}
      </section>

      <section id="workspace" className="workspace-grid">
        <aside className="side-panel" aria-label="Global runtime configuration">
          <div className="panel-heading">
            <span>Global</span>
            <strong>{project.name}</strong>
          </div>

          <label>
            project_root
            <input value="/content/activelearn_md" readOnly />
          </label>
          <label>
            input_mode
            <select defaultValue="auto" aria-label="input_mode">
              <option>auto</option>
              <option>upload</option>
              <option>demo</option>
            </select>
          </label>
          <label>
            random_seed
            <input value="42" readOnly />
          </label>
          <label>
            evaluator
            <select defaultValue="docking" aria-label="evaluator">
              <option>docking</option>
              <option>FEP</option>
              <option>MD</option>
              <option>QM</option>
              <option>assay</option>
            </select>
          </label>

          <div className="side-actions">
            <button type="button">Run diagnostics</button>
            <button type="button">Create folders</button>
            <button type="button">Cleanup cache</button>
          </div>
        </aside>

        <section className="work-panel" aria-label="ActiveLearn workspace">
          <div className="work-header">
            <div>
              <p className="section-kicker">Active module</p>
              <h2>ActiveLearn-MD Block 1</h2>
            </div>
            <div className="toolbar">
              <button type="button">Import notebook</button>
              <button type="button" className="primary">Run block</button>
            </div>
          </div>

          <div className="tabs" role="tablist" aria-label="ActiveLearn sections">
            {tabs.map((tab) => (
              <button
                aria-selected={activeTab === tab.key}
                className={activeTab === tab.key ? "active" : ""}
                key={tab.key}
                onClick={() => setActiveTab(tab.key)}
                role="tab"
                type="button"
              >
                {tab.label}
              </button>
            ))}
          </div>

          <div className="tab-body">{renderTab(activeTab, smiles, setSmiles, quickScore)}</div>
        </section>
      </section>
    </main>
  );
}

function renderTab(
  tab: TabKey,
  smiles: string,
  setSmiles: (value: string) => void,
  quickScore: { atoms: number; complexity: number; uncertainty: string },
) {
  if (tab === "diagnostics") {
    return (
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>check</th>
              <th>details</th>
              <th>status</th>
            </tr>
          </thead>
          <tbody>
            {diagnostics.map(([check, details, status]) => (
              <tr key={check}>
                <td>{check}</td>
                <td>{details}</td>
                <td><span className="status-ok">{status}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  if (tab === "configuration") {
    return (
      <div className="config-grid">
        {configRows.map(([name, value]) => (
          <label key={name}>
            {name}
            <input value={value} readOnly />
          </label>
        ))}
      </div>
    );
  }

  if (tab === "data") {
    return (
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>path</th>
              <th>role</th>
              <th>pipeline</th>
              <th>status</th>
            </tr>
          </thead>
          <tbody>
            {datasets.map(([path, role, pipeline, status]) => (
              <tr key={path}>
                <td>{path}</td>
                <td>{role}</td>
                <td>{pipeline}</td>
                <td>{status}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  if (tab === "features") {
    return (
      <div className="feature-grid">
        {descriptors.map((item) => (
          <span key={item}>{item}</span>
        ))}
      </div>
    );
  }

  if (tab === "smiles") {
    return (
      <div className="smiles-grid">
        <label>
          smiles
          <input value={smiles} onChange={(event) => setSmiles(event.target.value)} />
        </label>
        <div className="metric-card">
          <small>parsed_atoms</small>
          <strong>{quickScore.atoms}</strong>
        </div>
        <div className="metric-card">
          <small>descriptor_density</small>
          <strong>{quickScore.complexity}</strong>
        </div>
        <div className="metric-card">
          <small>uncertainty_proxy</small>
          <strong>{quickScore.uncertainty}</strong>
        </div>
      </div>
    );
  }

  return (
    <div className="workflow">
      {[
        ["1", "Evaluated data", "Load known molecules, labels and context columns."],
        ["2", "Surrogate model", "Fit predictive models for docking regression."],
        ["3", "Uncertainty analysis", "Estimate calibration, diversity and domain coverage."],
        ["4", "Candidate scoring", "Rank molecules or molecule-evaluation pairs."],
        ["5", "Batch selection", "Export the next experiments and persist outputs."],
      ].map(([step, title, body]) => (
        <article key={step} className="workflow-step">
          <span>{step}</span>
          <div>
            <strong>{title}</strong>
            <p>{body}</p>
          </div>
        </article>
      ))}
    </div>
  );
}
