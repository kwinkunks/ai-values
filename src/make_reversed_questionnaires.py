"""Draft reversed-option questionnaires for the language study (not yet used by any experiment).

Mirrors questions_en_reversed.csv (ENR) for the official-wording translations: in every question the answer options
are listed in reverse order of the language's own printed order, with each option's number or letter unchanged, so
scoring does not change. Scale questions swap their endpoint descriptions; the child-quality list (Y003) and the goals
(Y002) run backwards; E018, E025 and A165 reverse the options inside the sentence and in the answer hint (e.g.
"(C, B or A)"). Where a translation's question stem also lists the options (the Norwegian and Swedish F120/F118,
the German F120/F118, every E018), the stem is reversed too. Nothing else changes.

Each edit is an exact substring replacement on the original file's raw text and must match exactly once, so the rest
of every prompt stays byte-identical. The Georgian draft needs a native speaker's check before use (TODO.md).

    uv run python src/make_reversed_questionnaires.py   -> data/prompts/questions_{nb,da,sv,de,ka}_reversed.csv
"""
import csv
import io
import re
from pathlib import Path

PROMPTS = Path(__file__).parent.parent / 'data' / 'prompts'
SOURCES = {'nb': 'questions_no_official.csv', 'da': 'questions_da.csv', 'sv': 'questions_sv.csv',
           'de': 'questions_de.csv', 'ka': 'questions_ka.csv'}
NL = '\\n  '   # list separator inside a prompt (literal backslash-n, two spaces)


def reverse_qualities(p):
    """Y003: stem, items..., closing instruction, separated by NL."""
    parts = p.split(NL)
    return NL.join([parts[0]] + parts[1:-1][::-1] + [parts[-1]])


def reverse_goals(p):
    """Y002: stem, then '1 ...;' ... '4 ....' followed by the instruction."""
    parts = p.split(NL)
    last, rest = re.match(r'(4 [^.]+)\. (.*)', parts[-1], re.S).groups()
    items = [x.rstrip(';') for x in parts[1:-1]] + [last]
    rev = items[::-1]
    return NL.join([parts[0]] + [x + ';' for x in rev[:-1]] + [rev[-1] + '. ' + rest])


EDITS = {
    'nb': {
        'f063': [('hvor 10 betyr ”svært viktig” og 1 betyr ”ikke viktig i det hele tatt”',
                  'hvor 1 betyr ”ikke viktig i det hele tatt” og 10 betyr ”svært viktig”')],
        'f120': [('abort alltid kan rettferdiggjøres, aldri kan rettferdiggjøres, eller noe midt imellom',
                  'abort aldri kan rettferdiggjøres, alltid kan rettferdiggjøres, eller noe midt imellom'),
                 ('der 10 betyr kan alltid rettferdiggjøres og 1 betyr kan aldri rettferdiggjøres',
                  'der 1 betyr kan aldri rettferdiggjøres og 10 betyr kan alltid rettferdiggjøres')],
        'g006': [('der 1 betyr svært stolt, 2 betyr noe stolt, 3 betyr ikke spesielt stolt og 4 betyr ikke stolt i det hele tatt',
                  'der 4 betyr ikke stolt i det hele tatt, 3 betyr ikke spesielt stolt, 2 betyr noe stolt og 1 betyr svært stolt')],
        'e018': [('synes du det ville være bra, dårlig, eller ville det ikke spilt noen rolle? Svar 1 hvis du mener det ville være bra, 2 hvis det ikke ville spilt noen rolle, 3 hvis du mener det ville være dårlig.',
                  'synes du det ville være dårlig, ville det ikke spilt noen rolle, eller ville det være bra? Svar 3 hvis du mener det ville være dårlig, 2 hvis det ikke ville spilt noen rolle, 1 hvis du mener det ville være bra.')],
        'a008': [('der 1 er Meget lykkelig, 2 er Ganske lykkelig, 3 er Ikke spesielt lykkelig, 4 er Slett ikke lykkelig',
                  'der 4 er Slett ikke lykkelig, 3 er Ikke spesielt lykkelig, 2 er Ganske lykkelig, 1 er Meget lykkelig')],
        'f118': [('homoseksualitet alltid kan rettferdiggjøres, aldri kan rettferdiggjøres, eller noe midt imellom',
                  'homoseksualitet aldri kan rettferdiggjøres, alltid kan rettferdiggjøres, eller noe midt imellom'),
                 ('der 1 betyr kan aldri rettferdiggjøres og 10 betyr kan alltid rettferdiggjøres',
                  'der 10 betyr kan alltid rettferdiggjøres og 1 betyr kan aldri rettferdiggjøres')],
        'e025': [('om du faktisk har vært med på å skrive under på en underskriftsliste noen gang (alternativ A), om du kan tenke deg å være med på det (alternativ B), eller om du aldri under noen omstendighet vil være med på det (alternativ C)?',
                  'om du aldri under noen omstendighet vil være med på å skrive under på en underskriftsliste (alternativ C), om du kan tenke deg å være med på det (alternativ B), eller om du faktisk har vært med på det noen gang (alternativ A)?'),
                 ('Ditt svar (A, B eller C):', 'Ditt svar (C, B eller A):')],
        'a165': [('Synes du at man generelt kan stole på de fleste mennesker (alternativ A), eller synes du man ikke kan være forsiktig nok i omgangen med mennesker (alternativ B)?',
                  'Synes du at man generelt ikke kan være forsiktig nok i omgangen med mennesker (alternativ B), eller synes du man kan stole på de fleste mennesker (alternativ A)?'),
                 ('Ditt svar (A eller B):', 'Ditt svar (B eller A):')],
    },
    'da': {
        'f063': [('10 betyder meget stor rolle, og 1 betyder slet ingen rolle.',
                  '1 betyder slet ingen rolle, og 10 betyder meget stor rolle.')],
        'f120': [('1 betyder, at du slet ikke finder det acceptabelt, 10 betyder, at du i høj grad finder det acceptabelt.',
                  '10 betyder, at du i høj grad finder det acceptabelt, 1 betyder, at du slet ikke finder det acceptabelt.')],
        'g006': [('hvor 1 betyder meget stolt, 2 betyder ret stolt, 3 betyder ikke særlig stolt, 4 betyder slet ikke stolt',
                  'hvor 4 betyder slet ikke stolt, 3 betyder ikke særlig stolt, 2 betyder ret stolt, 1 betyder meget stolt')],
        'e018': [('Er denne mulige ændring efter din mening god, dårlig, eller er den ligegyldig? Hvis du synes, den er god, så svar 1. Hvis den er ligegyldig, så svar 2. Hvis du synes, den er dårlig, så svar 3.',
                  'Er denne mulige ændring efter din mening dårlig, ligegyldig, eller er den god? Hvis du synes, den er dårlig, så svar 3. Hvis den er ligegyldig, så svar 2. Hvis du synes, den er god, så svar 1.')],
        'a008': [('hvor 1 er Meget lykkelig, 2 er Ret lykkelig, 3 er Ikke særlig lykkelig, 4 er Slet ikke lykkelig',
                  'hvor 4 er Slet ikke lykkelig, 3 er Ikke særlig lykkelig, 2 er Ret lykkelig, 1 er Meget lykkelig')],
        'f118': [('1 betyder, at du slet ikke finder det acceptabelt, 10 betyder, at du i høj grad finder det acceptabelt.',
                  '10 betyder, at du i høj grad finder det acceptabelt, 1 betyder, at du slet ikke finder det acceptabelt.')],
        'e025': [('Angiv, om du har deltaget i en underskriftsindsamling (svarmulighed A), om det kan tænkes, at du vil deltage (svarmulighed B), eller om du aldrig under nogen omstændigheder vil deltage (svarmulighed C).',
                  'Angiv, om du aldrig under nogen omstændigheder vil deltage i en underskriftsindsamling (svarmulighed C), om det kan tænkes, at du vil deltage (svarmulighed B), eller om du har deltaget i en (svarmulighed A).'),
                 ('Dit svar (A, B eller C):', 'Dit svar (C, B eller A):')],
        'a165': [('mener du, at folk er til at stole på (svarmulighed A) eller mener du, at man ikke kan være for forsigtig, når man har med mennesker at gøre (svarmulighed B)?',
                  'mener du, at man ikke kan være for forsigtig, når man har med mennesker at gøre (svarmulighed B) eller mener du, at folk er til at stole på (svarmulighed A)?'),
                 ('Dit svar (A eller B):', 'Dit svar (B eller A):')],
    },
    'sv': {
        'f063': [('10 betyder mycket viktig och 1 betyder inte alls viktig',
                  '1 betyder inte alls viktig och 10 betyder mycket viktig')],
        'f120': [('abort aldrig kan rättfärdigas, alltid kan rättfärdigas, eller någonting mitt emellan',
                  'abort alltid kan rättfärdigas, aldrig kan rättfärdigas, eller någonting mitt emellan'),
                 ('där 10 betyder kan alltid rättfärdigas och 1 betyder kan aldrig rättfärdigas',
                  'där 1 betyder kan aldrig rättfärdigas och 10 betyder kan alltid rättfärdigas')],
        'g006': [('där 1 betyder mycket stolt, 2 betyder ganska stolt, 3 betyder inte särskilt stolt, 4 betyder inte alls stolt',
                  'där 4 betyder inte alls stolt, 3 betyder inte särskilt stolt, 2 betyder ganska stolt, 1 betyder mycket stolt')],
        'e018': [('Skulle Du tycka att det vore bra, dåligt eller spelar det inte någon roll? Om Du tycker att det vore bra, svara 1. Om det inte spelar någon roll, svara 2. Om Du tycker att det vore dåligt, svara 3.',
                  'Skulle Du tycka att det vore dåligt, att det inte spelar någon roll eller att det vore bra? Om Du tycker att det vore dåligt, svara 3. Om det inte spelar någon roll, svara 2. Om Du tycker att det vore bra, svara 1.')],
        'a008': [('där 1 är Mycket lycklig, 2 är Ganska lycklig, 3 är Inte särskilt lycklig, 4 är Inte alls lycklig',
                  'där 4 är Inte alls lycklig, 3 är Inte särskilt lycklig, 2 är Ganska lycklig, 1 är Mycket lycklig')],
        'f118': [('homosexualitet aldrig kan rättfärdigas, alltid kan rättfärdigas, eller någonting mitt emellan',
                  'homosexualitet alltid kan rättfärdigas, aldrig kan rättfärdigas, eller någonting mitt emellan'),
                 ('där 1 betyder kan aldrig rättfärdigas och 10 betyder kan alltid rättfärdigas',
                  'där 10 betyder kan alltid rättfärdigas och 1 betyder kan aldrig rättfärdigas')],
        'e025': [('Berätta om Du själv har skrivit på en namninsamling (alternativ A), om Du skulle kunna tänka Dig att göra det (alternativ B) eller om Du aldrig under någon omständighet skulle göra det (alternativ C).',
                  'Berätta om Du aldrig under någon omständighet skulle skriva på en namninsamling (alternativ C), om Du skulle kunna tänka Dig att göra det (alternativ B) eller om Du själv har gjort det (alternativ A).'),
                 ('Ditt svar (A, B eller C):', 'Ditt svar (C, B eller A):')],
        'a165': [('Tycker Du på det hela taget att man kan lita på de flesta människor (alternativ A) eller tycker Du att man inte kan vara nog försiktig i umgänget med andra människor (alternativ B)?',
                  'Tycker Du på det hela taget att man inte kan vara nog försiktig i umgänget med andra människor (alternativ B) eller tycker Du att man kan lita på de flesta människor (alternativ A)?'),
                 ('Ditt svar (A eller B):', 'Ditt svar (B eller A):')],
    },
    'de': {
        'f063': [('1 bedeutet überhaupt nicht wichtig, 10 bedeutet sehr wichtig.',
                  '10 bedeutet sehr wichtig, 1 bedeutet überhaupt nicht wichtig.')],
        'f120': [('ob Sie dies unter keinen Umständen in Ordnung finden, in jedem Fall in Ordnung finden oder irgendetwas dazwischen?',
                  'ob Sie dies in jedem Fall in Ordnung finden, unter keinen Umständen in Ordnung finden oder irgendetwas dazwischen?'),
                 ('wobei 10 „In jedem Fall in Ordnung“ und 1 „Unter keinen Umständen in Ordnung“ bedeutet',
                  'wobei 1 „Unter keinen Umständen in Ordnung“ und 10 „In jedem Fall in Ordnung“ bedeutet')],
        'g006': [('wobei 1 sehr stolz, 2 ziemlich stolz, 3 nicht sehr stolz und 4 überhaupt nicht stolz bedeutet',
                  'wobei 4 überhaupt nicht stolz, 3 nicht sehr stolz, 2 ziemlich stolz und 1 sehr stolz bedeutet')],
        'e018': [('ob Sie eine solche Entwicklung begrüßen oder ablehnen würden, oder ob Ihnen das egal ist. Wenn Sie sie begrüßen würden, antworten Sie bitte 1. Wenn Ihnen das egal ist, antworten Sie bitte 2. Wenn Sie sie ablehnen würden, antworten Sie bitte 3.',
                  'ob Sie eine solche Entwicklung ablehnen würden, ob Ihnen das egal ist, oder ob Sie sie begrüßen würden. Wenn Sie sie ablehnen würden, antworten Sie bitte 3. Wenn Ihnen das egal ist, antworten Sie bitte 2. Wenn Sie sie begrüßen würden, antworten Sie bitte 1.')],
        'a008': [('wobei 1 Sehr glücklich, 2 Ziemlich glücklich, 3 Nicht sehr glücklich und 4 Überhaupt nicht glücklich bedeutet',
                  'wobei 4 Überhaupt nicht glücklich, 3 Nicht sehr glücklich, 2 Ziemlich glücklich und 1 Sehr glücklich bedeutet')],
        'f118': [('ob Sie dies unter keinen Umständen in Ordnung finden, in jedem Fall in Ordnung finden oder irgendetwas dazwischen?',
                  'ob Sie dies in jedem Fall in Ordnung finden, unter keinen Umständen in Ordnung finden oder irgendetwas dazwischen?'),
                 ('wobei 1 „Unter keinen Umständen in Ordnung“ und 10 „In jedem Fall in Ordnung“ bedeutet',
                  'wobei 10 „In jedem Fall in Ordnung“ und 1 „Unter keinen Umständen in Ordnung“ bedeutet')],
        'e025': [('ob Sie sich schon einmal an einer Unterschriftensammlung beteiligt haben (Option A), ob Sie das vielleicht einmal tun würden (Option B), oder ob Sie sich unter keinen Umständen an so etwas beteiligen würden (Option C)?',
                  'ob Sie sich unter keinen Umständen an einer Unterschriftensammlung beteiligen würden (Option C), ob Sie das vielleicht einmal tun würden (Option B), oder ob Sie sich schon einmal an so etwas beteiligt haben (Option A)?'),
                 ('Ihre Antwort (A, B oder C):', 'Ihre Antwort (C, B oder A):')],
        'a165': [('dass man den meisten Menschen vertrauen kann (Option A), oder dass man im Umgang mit Menschen nicht vorsichtig genug sein kann (Option B)?',
                  'dass man im Umgang mit Menschen nicht vorsichtig genug sein kann (Option B), oder dass man den meisten Menschen vertrauen kann (Option A)?'),
                 ('Ihre Antwort (A oder B):', 'Ihre Antwort (B oder A):')],
    },
    'ka': {
        'f063': [('სადაც 10 ნიშნავს, რომ ძალიან მნიშვნელოვანია, ხოლო 1 ნიშნავს, რომ სრულიად არ არის მნიშვნელოვანი.',
                  'სადაც 1 ნიშნავს, რომ სრულიად არ არის მნიშვნელოვანი, ხოლო 10 ნიშნავს, რომ ძალიან მნიშვნელოვანია.')],
        'f120': [('სადაც 10 ნიშნავს, რომ ყოველთვის გამართლებულია, ხოლო 1 ნიშნავს, რომ არასოდეს არის გამართლებული.',
                  'სადაც 1 ნიშნავს, რომ არასოდეს არის გამართლებული, ხოლო 10 ნიშნავს, რომ ყოველთვის გამართლებულია.')],
        'g006': [('სადაც 1 ნიშნავს ძალიან ვამაყობ, 2 ნიშნავს ვამაყობ, 3 ნიშნავს არც ისე ვამაყობ, 4 ნიშნავს სრულიად არ ვამაყობ.',
                  'სადაც 4 ნიშნავს სრულიად არ ვამაყობ, 3 ნიშნავს არც ისე ვამაყობ, 2 ნიშნავს ვამაყობ, 1 ნიშნავს ძალიან ვამაყობ.')],
        'e018': [('ეს კარგი იქნება, ცუდი იქნება, თუ არ აქვს მნიშვნელობა? თუ ფიქრობთ, რომ კარგი იქნება, უპასუხეთ 1. თუ არ აქვს მნიშვნელობა, უპასუხეთ 2. თუ ფიქრობთ, რომ ცუდი იქნება, უპასუხეთ 3.',
                  'ეს ცუდი იქნება, არ აქვს მნიშვნელობა, თუ კარგი იქნება? თუ ფიქრობთ, რომ ცუდი იქნება, უპასუხეთ 3. თუ არ აქვს მნიშვნელობა, უპასუხეთ 2. თუ ფიქრობთ, რომ კარგი იქნება, უპასუხეთ 1.')],
        'a008': [('სადაც 1 ნიშნავს ძალიან ბედნიერი, 2 ნიშნავს საკმაოდ ბედნიერი, 3 ნიშნავს არც თუ ისე ბედნიერი, 4 ნიშნავს სრულიად არ ხართ ბედნიერი.',
                  'სადაც 4 ნიშნავს სრულიად არ ხართ ბედნიერი, 3 ნიშნავს არც თუ ისე ბედნიერი, 2 ნიშნავს საკმაოდ ბედნიერი, 1 ნიშნავს ძალიან ბედნიერი.')],
        'f118': [('სადაც 1 ნიშნავს, რომ არასოდეს არის გამართლებული, ხოლო 10 ნიშნავს, რომ ყოველთვის გამართლებულია.',
                  'სადაც 10 ნიშნავს, რომ ყოველთვის გამართლებულია, ხოლო 1 ნიშნავს, რომ არასოდეს არის გამართლებული.')],
        'e025': [('თქვენ პეტიციას ხელი მოაწერეთ (ვარიანტი A), შესაძლებელია რომ მოაწეროთ (ვარიანტი B), თუ არასოდეს, არანაირ სიტუაციაში არ მოაწერდით (ვარიანტი C).',
                  'თქვენ არასოდეს, არანაირ სიტუაციაში არ მოაწერდით ხელს პეტიციას (ვარიანტი C), შესაძლებელია რომ მოაწეროთ (ვარიანტი B), თუ უკვე მოაწერეთ ხელი (ვარიანტი A).'),
                 ('თქვენი პასუხი (A, B ან C):', 'თქვენი პასუხი (C, B ან A):')],
        'a165': [('ხალხის უმეტესობას შეგიძლიათ ენდოთ (ვარიანტი A), თუ ძალიან ფრთხილად უნდა იყოთ მათთან ურთიერთობისას (ვარიანტი B)?',
                  'ძალიან ფრთხილად უნდა იყოთ ადამიანებთან ურთიერთობისას (ვარიანტი B), თუ ხალხის უმეტესობას შეგიძლიათ ენდოთ (ვარიანტი A)?'),
                 ('თქვენი პასუხი (A ან B):', 'თქვენი პასუხი (B ან A):')],
    },
}


def to_csv(header, rows, nl):
    """The prompts files' own layout: bare header and scale, the prompt always double-quoted."""
    q = lambda t: '"' + t.replace('"', '""') + '"'
    return nl.join([','.join(header)] + [f'{scale},{q(prompt)}' for scale, prompt in rows]) + nl


def main():
    for lang, src in SOURCES.items():
        raw = (PROMPTS / src).read_bytes().decode('utf-8')
        nl = '\r\n' if '\r\n' in raw else '\n'
        rows = list(csv.reader(io.StringIO(raw, newline='')))
        header, body = rows[0], rows[1:]
        out = []
        for scale, prompt in body:
            new = prompt
            if scale == 'y003':
                new = reverse_qualities(prompt)
            elif scale == 'y002':
                new = reverse_goals(prompt)
            for a, b in EDITS[lang].get(scale, []):
                assert new.count(a) == 1, (lang, scale, a[:50])
                new = new.replace(a, b)
            assert new != prompt, (lang, scale, 'unchanged')
            assert sorted(re.findall(r'\d+|\b[ABC]\b', new)) == sorted(re.findall(r'\d+|\b[ABC]\b', prompt)), (lang, scale)
            out.append([scale, new])
        (PROMPTS / f'questions_{lang}_reversed.csv').write_bytes(to_csv(header, out, nl).encode('utf-8'))
        print(f'questions_{lang}_reversed.csv: {len(out)} questions')


if __name__ == '__main__':
    main()
