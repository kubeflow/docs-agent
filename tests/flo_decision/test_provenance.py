from flo_decision.provenance import drop_rule, provenance


def test_trust_root_domains_and_subdomains_are_official():
    assert provenance("https://www.kubeflow.org/docs/started/")["source"] == "official"
    assert provenance("https://trainer.kubeflow.org/en/latest/")["source"] == "official"


def test_lookalike_domain_is_not_official():
    assert provenance("https://kubeflow.org.example.com/x")["source"] == "unverified"


def test_owner_in_path_hosts_use_the_org():
    assert provenance("https://github.com/kubeflow/manifests/tree/master/applications")["source"] == "official"
    assert provenance("https://ghcr.io/kubeflow/notebook-controller")["source"] == "official"
    assert provenance("https://github.com/kubeflow-incubator/charts")["source"] == "incubator"
    assert provenance("https://github.com/someone/kubeflow-helm") == {
        "source": "third-party",
        "publisher": "github.com/someone",
    }
    assert provenance("https://kubeflow.github.io/spark-operator")["source"] == "official"
    assert provenance("https://someone.github.io/kubeflow-manifests")["source"] == "third-party"


def test_registry_path_is_not_publisher_evidence():
    p = provenance("https://artifacthub.io/packages/helm/kubeflow/kubeflow")
    assert p == {"source": "unverified", "publisher": "artifacthub.io"}
    assert provenance("https://artifacthub.io/x", publisher="someone")["source"] == "third-party"
    assert provenance("https://github.com/someone/x", publisher="kubeflow")["source"] == "third-party"


def test_scope_keeps_third_party_on_topic_and_drops_private_or_off_topic():
    assert drop_rule("https://github.com/someone/kubeflow-helm-chart") is None
    assert drop_rule("https://medium.com/@x/post", "Deploying Kubeflow with Helm") is None
    assert drop_rule("https://pypi.org/project/kfp/", "kfp - Kubeflow Pipelines SDK") is None
    assert drop_rule("https://www.kubeflow.org/docs/") is None
    assert drop_rule("https://mlflow.org/docs/helm", "MLflow Helm") == "off_topic"
    assert drop_rule("http://flo-web-mcp.docs-agent.svc.cluster.local/kubeflow") == "host_private"
    assert drop_rule("http://192.0.2.1/kubeflow") == "host_private"
    assert drop_rule("http://localhost:8080/kubeflow") == "host_private"
    assert drop_rule("file:///etc/kubeflow") == "host_private"
    assert drop_rule("https://www.searxng.com/search?q=Kubeflow+Notebook") == "search_engine"
    assert drop_rule("https://github.com/search?q=kubeflow+helm") == "search_engine"
