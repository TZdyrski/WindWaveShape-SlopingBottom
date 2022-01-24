latexdiff-vc --git -r $1 -t CCHANGEBAR --append-safecmd='pdv,SI,num' \
  --config="PICTUREENV=(?:picture|DIFnomarkup|spreadtab)[\w\d*@]*" $2
