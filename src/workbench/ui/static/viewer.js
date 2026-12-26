async function renderStructure(element) {
  const viewer = $3Dmol.createViewer(element, {backgroundColor: "#f6f9fc"});
  const read = async (url) => {
    const response = await fetch(url);
    if (!response.ok) throw new Error("Artifact unavailable");
    return response.text();
  };
  const format = element.dataset.format;
  viewer.addModel(await read(element.dataset.model), format);
  viewer.setStyle({}, {cartoon: format === "cif" ? {
    colorfunc: (atom) => atom.b >= 90 ? "#2255aa" : atom.b >= 70 ? "#53a8f0" :
      atom.b >= 50 ? "#f1c241" : "#ec7127"
  } : {color: "#8ba9ca"}});
  const poses = (element.dataset.poses || "").split(" ").filter(Boolean);
  for (const pose of poses) {
    const ligand = viewer.addModel(await read(pose), "sdf");
    ligand.setStyle({}, {stick: {colorscheme: "greenCarbon"}});
  }
  viewer.zoomTo();
  viewer.render();
  element.dataset.loaded = "true";
}

for (const element of document.querySelectorAll(".viewer")) {
  renderStructure(element).catch(() => {
    element.textContent = "The structure could not be rendered.";
    element.dataset.loaded = "false";
  });
}
