"""Checks 55 claims whose answer is known, to measure how often "Check a claim" is right.

Run:  .\\.venv\\Scripts\\python.exe test_claims.py

25 claims are true, 25 are false, and 5 are about things that don't exist. A wrong verdict is the worst result. "Not found"
only means that Knowvia wasn't sure.
"""
from concurrent.futures import ThreadPoolExecutor

from test_helpers import Report, backend, slow_down

TRUE = """
Mount Everest is the highest mountain above sea level.
The Eiffel Tower was completed in 1889.
A water molecule is made of hydrogen and oxygen.
Neil Armstrong was the first person to walk on the Moon.
The Berlin Wall fell in 1989.
Most of the Amazon rainforest is in Brazil.
Albert Einstein received the Nobel Prize in Physics for explaining the photoelectric effect.
An adult human skeleton has about 206 bones.
Mars has two moons.
The Titanic sank in 1912.
India became independent in 1947.
Sound travels faster in water than in air.
Penicillin was discovered by Alexander Fleming.
Canberra is the capital of Australia.
The Great Barrier Reef lies off the coast of Queensland.
The blue whale is the largest animal known to have ever existed.
Marie Curie won two Nobel Prizes.
The Taj Mahal was built by order of Shah Jahan.
Octopuses have three hearts.
Venus is the hottest planet in the Solar System.
DNA has the shape of a double helix.
The Nile flows into the Mediterranean Sea.
The Python programming language was created by Guido van Rossum.
World War II ended in 1945.
In botany, a banana is a berry.
""".strip().split("\n")
FALSE = """
The Great Wall of China can be seen from the Moon with the naked eye.
Humans use only 10 percent of their brain.
Sydney is the capital of Australia.
The Eiffel Tower was completed in 1920.
The Titanic sank in 1922.
Albert Einstein was born in Austria.
Napoleon was much shorter than the average man of his time.
All bats are blind.
Lightning never strikes the same place twice.
Mars is the largest planet in the Solar System.
The Sahara is the largest desert in the world, larger than Antarctica.
Penicillin was discovered by Thomas Edison.
Vaccines cause autism.
World War I began in 1918.
The official language of Brazil is Spanish.
The Amazon River is in Africa.
The Moon is larger than the Earth.
The Taj Mahal was built by order of Akbar.
5G networks cause COVID-19.
Mount Kilimanjaro is in Nepal.
Spiders are insects.
The human heart has five chambers.
The Python programming language was created by Bill Gates.
The French Revolution began in 1889.
Goldfish have a memory of only three seconds.
""".strip().split("\n")
INVENTED = """
The Banawal effect in physics was discovered in 1987.
The town of Zorvania has 12,000 inhabitants.
The composer Elmo Trastevik wrote nine symphonies.
The Quillmark Treaty was signed in 1743.
The Velmora bird is the national bird of Portugal.
""".strip().split("\n")


def check(job: tuple) -> dict:
    claim, wanted = job
    try:
        for _, claims, _ in backend.check_claims(claim):
            pass
        result = claims[0]["result"] if claims else {}
        said = result.get("verdict", backend.NOT_FOUND) if claims else "No claim recognised"
        sentence, article = result.get("sentence", ""), result.get("article", {}).get("title", "")
    except Exception as error:
        said, sentence, article = f"No answer: {type(error).__name__}", "", ""
    verdicts = (backend.SUPPORTED, backend.CONTRADICTED)
    grade = "right" if said == wanted else "WRONG" if said in verdicts else "not sure"
    print(".", end="", flush=True)
    return {"claim": claim, "wanted": wanted, "said": said, "grade": grade, "sentence": sentence, "article": article}


def main():
    problems = backend.check_configuration()
    if problems:
        print("\n".join(problems))
        return
    slow_down()
    jobs = [(c, backend.SUPPORTED) for c in TRUE] + [(c, backend.CONTRADICTED) for c in FALSE] + [(c, backend.NOT_FOUND) for c in INVENTED]
    print(f"Checking {len(jobs)} claims. This takes about 10 minutes.")
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(check, jobs))
    print()

    report = Report("claims", "How often \"Check a claim\" is right")
    count = {g: sum(r["grade"] == g for r in results) for g in ("right", "not sure", "WRONG")}
    report.add(f"**{count['right']} of {len(results)} right, {count['not sure']} not sure, {count['WRONG']} wrong.**")
    report.add()
    rows = []
    for name, wanted in (("True claims", backend.SUPPORTED), ("False claims", backend.CONTRADICTED), ("Invented things", backend.NOT_FOUND)):
        part = [r["grade"] for r in results if r["wanted"] == wanted]
        rows.append([name, len(part), part.count("right"), part.count("not sure"), part.count("WRONG")])
    report.table(["", "Claims", "Right", "Not sure", "Wrong"], rows)
    report.table(["Result", "Claim", "Knowvia said", "Article", "Sentence"],
                 [[r["grade"], r["claim"], r["said"], r["article"], r["sentence"][:220]] for r in sorted(results, key=lambda r: ("WRONG", "not sure", "right").index(r["grade"]))])
    report.save()


if __name__ == "__main__":
    main()
