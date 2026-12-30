"""Tiny stand-ins for LangChain / LangGraph apps. They only need an .invoke() method."""


class EchoChain:
    def invoke(self, payload):
        return {"answer": f"You asked: {payload['question']}", "context": ["some passage"], "sources": ["doc_001"]}


class Doc:
    def __init__(self, text, source):
        self.page_content = text
        self.metadata = {"source": source}


class DocChain:
    def invoke(self, payload):
        return {"result": "Paris.", "context": [Doc("France's capital is Paris.", "doc_x")]}


class Message:
    content = "plain message answer"


class BareModel:
    def invoke(self, payload):
        return Message()


def make_chain():
    return EchoChain()
