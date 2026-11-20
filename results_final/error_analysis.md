# Error analysis (distilbert_20000) - 303 of 1000 questions have EM=0

**1. [date]** Q: Which logo was used for the third Doctor Who's last season?  
Gold: `The logo from 1973–80` | Predicted: `The following logo` | F1=0.40  
Context: ... used in the television movie featuring the Eighth Doctor was an updated version of the logo used for the Third Doctor. The logo from 1973–80 was used for the Third Doctor's final season and for the majority of the Fourth...  
Reason: partial overlap: boundary error on the span

**2. [date]** Q: In what year was an early admission program reintroduced?  
Gold: `2016` | Predicted: `2007 as the program was believed to disadvantage low-income and under-represented minority applicants applying to selective universities, yet for the class of 2016` | F1=0.09  
Context: ...advantage low-income and under-represented minority applicants applying to selective universities, yet for the class of 2016 an Early Action program was reintroduced....  
Reason: over-long span: prediction contains the gold answer plus extra words

**3. [date]** Q: What music did the fourth soundtrack feature?  
Gold: `music from the 2008–2010 specials` | Predicted: `two disc special edition` | F1=0.00  
Context: ...d and fourth series respectively. The fourth was released on 4 October 2010 as a two disc special edition and contained music from the 2008–2010 specials (The Next Doctor to End of Time Part 2). The soundtrack for Series 5 was releas...  
Reason: numeric/date question answered with a non-numeric span

**4. [long (>=4 words)]** Q: Brownlee argues disobedience can be justified toward what institutions?  
Gold: `trade unions, banks, and private universities` | Predicted: `governmental entities` | F1=0.00  
Context: ...nmental entities. Brownlee argues that disobedience in opposition to the decisions of non-governmental agencies such as trade unions, banks, and private universities can be justified if it reflects "a larger challenge to the legal system that pe...  
Reason: wrong entity: model picked a different span of the same type (distractor / insufficient reasoning)

**5. [long (>=4 words)]** Q: What is another way to state the condition that infinitely many primes can exist only if a and q are coprime?  
Gold: `their greatest common divisor is one` | Predicted: `Dirichlet's theorem on arithmetic progressions` | F1=0.00  
Context: ...can have infinitely many primes only when a and q are coprime, i.e., their greatest common divisor is one. If this necessary condition is satisfied, Dirichlet's theorem on arithmetic pr...  
Reason: wrong entity: model picked a different span of the same type (distractor / insufficient reasoning)

**6. [long (>=4 words)]** Q: What does quadratic reciprocity seek to achieve?  
Gold: `the solvability of quadratic equations` | Predicted: `solvability` | F1=0.40  
Context: ...the ring of integers of quadratic number fields can be used in proving quadratic reciprocity, a statement that concerns the solvability of quadratic equations...  
Reason: under-long span: prediction is only part of a multi-word answer

**7. [name (multi-word)]** Q: Who were the defending Super Bowl champions?  
Gold: `New England Patriots` | Predicted: `Arizona Cardinals` | F1=0.00  
Context: ...nce since the franchise was founded in 1995. The Broncos finished the regular season with a 12–4 record, and denied the New England Patriots a chance to defend their title from Super Bowl XLIX by defeating them 20–18 in ...  
Reason: wrong entity: model picked a different span of the same type (distractor / insufficient reasoning)

**8. [name (multi-word)]** Q: What aspect of the economy did Genghis Khan exploit for intelligence gathering?  
Gold: `Yam route systems` | Predicted: `military strategies showed a deep interest in gathering good intelligence and understanding the motivations of his rivals, exemplified by his extensive spy network and Yam route systems` | F1=0.33  
Context: ...thering good intelligence and understanding the motivations of his rivals, exemplified by his extensive spy network and Yam route systems. He seemed to be a quick student, adopting new technologies and ideas that he e...  
Reason: over-long span: prediction contains the gold answer plus extra words

**9. [name (multi-word)]** Q: Who stated a change of the length of the Rhine?  
Gold: `Knaurs Lexikon` | Predicted: `the German encyclopedia Knaurs Lexikon` | F1=0.67  
Context: ...Until 1932 the generally accepted length of the Rhine was 1,230 kilometres (764 miles). In 1932 the German encyclopedia Knaurs Lexikon stated the length as 1,320 kilometres (820 miles), presumably a typographical e...  
Reason: over-long span: prediction contains the gold answer plus extra words

**10. [name (single)]** Q: Which month is the first in the year Parliament takes a two week vacation?  
Gold: `April` | Predicted: `April and October` | F1=0.50  
Context: ...sdays and Thursdays from early January to late June and from early September to mid December, with two-week recesses in April and October. Plenary meetings in the debating chamber usually take place on Wed...  
Reason: over-long span: prediction contains the gold answer plus extra words

**11. [name (single)]** Q: What crew did Eisele eventually get relocated to after having surgery and not making the first mission?  
Gold: `AS-205` | Predicted: `KC135` | F1=0.00  
Context: ...Gemini veteran Wally Schirra, Eisele, and rookie Walter Cunningham were announced on September 29 as the prime crew for AS-205....  
Reason: wrong number/date: another figure in the paragraph was chosen (distractor)

**12. [name (single)]** Q: What day of the week are general elections held?  
Gold: `Thursday` | Predicted: `first Thursday` | F1=0.67  
Context: ...Under the Scotland Act 1998, ordinary general elections for the Scottish Parliament are held on the first Thursday in May every four years (1999, 2003, 2007 and so on). The date of the poll may ...  
Reason: over-long span: prediction contains the gold answer plus extra words

**13. [number]** Q: What are the total number of votes to be counted during the voting process?  
Gold: `352` | Predicted: `260 of the 352` | F1=0.50  
Context: ... inversely to member state size, so smaller member states are not dominated by larger member states. In total there are 352 votes, but for most acts there must be a qualified majority vote, if not consen...  
Reason: over-long span: prediction contains the gold answer plus extra words

**14. [number]** Q: What is the high end of the temperature range in winter?  
Gold: `70` | Predicted: `90-60's` | F1=0.00  
Context: ... or mild and wet. Serious rain can occur unusually. In the summers, temperature ranges are 90-60's while as winters are 70-50's, usually all of Southern California have Mediterranean climate. But snow i...  
Reason: wrong number/date: another figure in the paragraph was chosen (distractor)

