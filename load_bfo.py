from rdflib import Graph, RDF, RDFS, OWL, URIRef

g = Graph()
g.parse("bfo_classes_only.owl", format="xml")

classes = [c for c in g.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)]
label = {c: str(g.value(c, RDFS.label)) for c in classes}
edges = [(label[c], label[p]) for c in classes
         for p in g.objects(c, RDFS.subClassOf) if p in label]  # (child, parent)

print(len(classes), "classes")
print(len(edges), "edges")
for child, parent in edges:
    print(f"{child}  ->  {parent}")