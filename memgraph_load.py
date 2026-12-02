"""Optional: load output/graph.cypher into a running Memgraph (guide section 13).  UNTESTED against a live server
(none was available while building the POC).  pip install neo4j ; docker run -p 7687:7687 memgraph/memgraph
Usage: python memgraph_load.py [bolt://localhost:7687]"""
import sys
from pathlib import Path

from neo4j import GraphDatabase

uri = sys.argv[1] if len(sys.argv) > 1 else "bolt://localhost:7687"
script = (Path(__file__).parent / "output" / "graph.cypher").read_text(encoding="utf-8")
with GraphDatabase.driver(uri, auth=None) as driver, driver.session() as session:
    for stmt in (s.strip() for s in script.split(";\n") if s.strip()):
        try:
            session.run(stmt)
        except Exception as exc:                      # schema statements fail harmlessly on re-runs
            print("skip:", stmt[:70], "->", str(exc)[:80])
print("loaded", uri)
