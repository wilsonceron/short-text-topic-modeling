#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Weighted word-transition network construction.

Every word of the preprocessed corpus becomes a vertex and every
consecutive word pair inside a post becomes a directed transition.
Repeated transitions are aggregated into raw-count edge weights (not
normalized probabilities) on an igraph graph managed by
:class:`complexNetwork.ComplexNetwork`.
"""

import argparse
import igraph
import nltk
import numpy as np
import sys
from argparse import RawTextHelpFormatter
import complexNetwork
import pandas as pd
from collections import Counter

class MarkovChain:
	"""
	Builds the weighted word-transition network for one time window.

	Args:
	    path (str): Output directory for this window's graph files.
	    outputfile (str): Base name for output files.
	    word (list): Flat list of preprocessed tokens of the window; vertices are
	        created from it and word frequencies are counted from it.
	"""

	def __init__( self, path,outputfile, word):
		"""
		Create one vertex per token and prepare empty transition lists.
		"""
	
		self.path				=	path		
		self.outputfile			=	outputfile		
		self.numberOfWords		=	len (word)
		self.word_freqs_dict	=	dict(Counter(word))
		self.word				=	list(set(word))
		self.distinctWord		=	len(word)
		self.n					=	len(word)
		self.id_list			=	list(range(0,self.n))
		self.word_dict			=	dict(zip(word, self.id_list))
		self.tweets				=	[]
		self.cn	=	complexNetwork.ComplexNetwork(self.path, self.outputfile)

		self.cn.add_vertices(self.n)
		self.cn.set_vs("label",word)
		self.cn.set_vs("wid",self.id_list)
		self.x			=	[]
		self.y			=	[]
		self.w			=	[]


	def makingEdges(self, t_id_list ,tweet):
		"""
		Record the consecutive word transitions of one preprocessed post.

		Each adjacent pair contributes one unit of weight later aggregated by
		:meth:`addingEdges`; the post's ids and transitions are kept so
		communities can be traced back to their tweets.
		"""

		w	=	[]
		for index in  range(0, ( len(tweet)-1 )	):
			i	=	self.word_dict.get(tweet[index])
			j	=	self.word_dict.get(tweet[index+1])
			w.append(	( i,j)	)
			self.x.append(i)
			self.y.append(j)
			self.w.append(1)

		self.tweets.append(	[ t_id_list, w	]	) 	
		

	def addingEdges(self):
		"""
		Aggregate recorded transitions into weighted edges on the graph.

		Identical directed pairs are summed with pandas ``groupby``; the
		resulting raw counts become the edge weights.
		"""

		df			=	pd.DataFrame({ 'w':self.w,'y':self.y,'x':self.x},dtype=int)
		weight		=	pd.DataFrame({'weight' : df.groupby( [ "x", "y"] )['w'].sum()}, dtype=int).sort_values(by='weight', ascending=False) 
		print ("Making edges...\n")
		numberOfEdges = len(weight.index.values)

		print ("Number of vertices:\t%d" % (self.n))
		print ("Number of edges:\t%d" % (numberOfEdges))

		self.word_dict	=	[]
		self.id_list	=	[]
		self.word		=	[]

		print ("Adding edges to graph...\n")		


		for i in range(0, numberOfEdges ):
			s	=	weight.index.values[i][0]
			t	=	weight.index.values[i][1]
			w	=	weight.values[i][0]
			self.cn.add_edge(s,t,w)
			#print("%d/%d" % (i+1,numberOfEdges ))

	def  save_edges(self,path, filename):
			"""
			Delegate edge-list CSV export to the underlying ComplexNetwork.
			"""
			self.cn.save_edges(path, filename)

	def export(self,path):	
		"""
		Placeholder kept from the research code; exports happen elsewhere.
		"""
		pass
		#print ("Exporting gml file graph...\n")
		#self.cn.export(self.outputfile+"_markov", "gml",path)

		#print ("Exporting net file graph...\n")
		#cn.export(outputfile+"_markov", "net", markov=True )
		#cn.plot(outputfile+"_markov",	mylayout="large" , membership=None)

		#print ("Saving pickle file graph object...\n")
		#self.cn.writePickle(self.outputfile)


	def communityDetection(self,path, algorithm):
		"""
		Run community detection on the word network via ComplexNetwork.
		"""
		self.cn.communityDetection(path,algorithm, self.word_freqs_dict, self.tweets )
		pass



