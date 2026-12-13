import re
from collections.abc import Iterable, Mapping

_KEY_PATTERN = re.compile(r"[^a-z0-9+#]")

SKILL_ALIASES: Mapping[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "sqlserver": "SQL Server",
    "microsoftsqlserver": "SQL Server",
    "tsql": "T-SQL",
    "sql": "SQL",
    "nosql": "NoSQL",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ecmascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "node": "Node.js",
    "nodejs": "Node.js",
    "react": "React",
    "reactjs": "React",
    "angular": "Angular",
    "angularjs": "Angular",
    "vue": "Vue.js",
    "vuejs": "Vue.js",
    "nextjs": "Next.js",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "golang": "Go",
    "go": "Go",
    "csharp": "C#",
    "c#": "C#",
    "cplusplus": "C++",
    "c++": "C++",
    "dotnet": ".NET",
    "net": ".NET",
    "aspnet": "ASP.NET",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "aws": "AWS",
    "amazonwebservices": "AWS",
    "gcp": "Google Cloud",
    "googlecloud": "Google Cloud",
    "googlecloudplatform": "Google Cloud",
    "azure": "Azure",
    "microsoftazure": "Azure",
    "powerbi": "Power BI",
    "microsoftpowerbi": "Power BI",
    "tableau": "Tableau",
    "excel": "Excel",
    "msexcel": "Excel",
    "microsoftexcel": "Excel",
    "advancedexcel": "Excel",
    "ml": "Machine Learning",
    "machinelearning": "Machine Learning",
    "ai": "Artificial Intelligence",
    "artificialintelligence": "Artificial Intelligence",
    "genai": "Generative AI",
    "generativeai": "Generative AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "largelanguagemodels": "LLMs",
    "nlp": "NLP",
    "naturallanguageprocessing": "NLP",
    "cicd": "CI/CD",
    "git": "Git",
    "github": "GitHub",
    "restapi": "REST APIs",
    "restapis": "REST APIs",
    "rest": "REST APIs",
    "restful": "REST APIs",
    "restfulapis": "REST APIs",
    "autocad": "AutoCAD",
    "solidworks": "SolidWorks",
    "sap": "SAP",
    "salesforce": "Salesforce",
    "scikitlearn": "scikit-learn",
    "sklearn": "scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "pandas": "pandas",
    "numpy": "NumPy",
    "spark": "Apache Spark",
    "apachespark": "Apache Spark",
    "pyspark": "PySpark",
    "kafka": "Apache Kafka",
    "apachekafka": "Apache Kafka",
    "airflow": "Apache Airflow",
    "apacheairflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "databricks": "Databricks",
    "bigquery": "BigQuery",
    "googlebigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "amazonredshift": "Amazon Redshift",
    "lookerstudio": "Looker Studio",
    "googledatastudio": "Looker Studio",
    "datastudio": "Looker Studio",
    "r": "R",
    "rlanguage": "R",
    "rprogramming": "R",
    "datavisualization": "Data Visualization",
    "dataviz": "Data Visualization",
    "datamodeling": "Data Modeling",
    "etl": "ETL",
    "vba": "VBA",
    "googleanalytics": "Google Analytics",
    "jira": "Jira",
    "statistics": "Statistics",
    "statisticalanalysis": "Statistics",
    "communication": "Communication",
    "communicationskills": "Communication",
    "stakeholdermanagement": "Stakeholder Management",
    "projectmanagement": "Project Management",
    "agile": "Agile",
    "scrum": "Scrum",
    "linux": "Linux",
    "java": "Java",
    "springboot": "Spring Boot",
    "spring": "Spring",
    "terraform": "Terraform",
    "html": "HTML",
    "html5": "HTML",
    "css": "CSS",
    "css3": "CSS",
}


_SPELLING_VARIANTS = (("isation", "ization"), ("yse", "yze"), ("elling", "eling"))


def skill_key(name: str) -> str:
    key = _KEY_PATTERN.sub("", name.strip().lower())
    for british, american in _SPELLING_VARIANTS:
        key = key.replace(british, american)
    return key


class SkillCanonicalizer:
    def __init__(self, aliases: Mapping[str, str] = SKILL_ALIASES) -> None:
        self._aliases = {skill_key(alias): canonical for alias, canonical in aliases.items()}
        self._display_names: dict[str, str] = {}

    def canonical(self, name: str) -> str | None:
        cleaned = " ".join(name.split()).strip(" .,;:-")
        if not cleaned or len(cleaned) > 60:
            return None
        key = skill_key(cleaned)
        if not key:
            return None
        if key in self._aliases:
            return self._aliases[key]
        return self._display_names.setdefault(key, cleaned)

    def canonical_set(self, names: Iterable[str]) -> list[str]:
        unique: dict[str, None] = {}
        for name in names:
            canonical = self.canonical(name)
            if canonical:
                unique.setdefault(canonical, None)
        return list(unique)
